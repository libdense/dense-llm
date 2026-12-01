;; SPDX-License-Identifier: Apache-2.0
;; Copyright 2026 Merlin Numa <https://yggengine.com/contact> <https://github.com/libdense/dense-lm>
;;
;; dense-lm inference engine.
;;
;; A small language model forward pass written by hand in WebAssembly text.
;; No imports. The weights and tables arrive as one data segment, appended
;; by tools/build.py, and the weights are unpacked once by the start
;; function. The architecture is described in tools/arch.py.
;;
;; Names in double braces are layout constants that tools/build.py fills in
;; from the trained model's shape. Lines between ";;#if X" and ";;#end" are
;; kept only when the model needs feature X: A (attention blocks) or
;; R (recurrent blocks). The STACK placeholder in fw becomes one call per
;; layer of depth.
;;
;; Memory layout (byte addresses):
;;   0          tensor table: per tensor, f32 scale then i32 byte count
;;   {{SLOPES}} ALiBi slope per head, f32
;;   {{DBIAS}}  fixed decay-gate bias per channel, f32
;;   {{LSTART}} bitset: tokens allowed right after a newline
;;   {{MERGES}} tokenizer merges, two u16 token ids each
;;   {{PACKED}} packed weights, two signed 4-bit values per byte
;;   {{W0}}     unpacked weights as f32, already multiplied by their scale
;;   {{RING}}   per attention layer of depth, a ring of {{T}} slots of [q | k | v]
;;   {{RSTATE}} per recurrent layer of depth, [state | three conv inputs], d f32 each
;;   {{X}}      residual stream          {{HB}} normalized copy
;;   {{A}}      mixer output             {{UG}} recurrent [u | g]
;;   {{UC}}     convolved u              {{GD}} decay gate, low rank
;;   {{Z}}      decay gate               {{M}}  MLP hidden layer
;;   {{S}}      attention scores         {{LG}} logits, then probabilities
;;   {{MASK}}   sampling weight per token, 1 by default
;;
;; Exports:
;;   m   memory
;;   p   tokens consumed so far; set to 0 to start a new context
;;   z   xorshift32 state; set to any nonzero value to seed the sampler
;;   f   f(token): run one token through the model
;;   s   s(token, temperature) -> next token, sampled from probability * mask
;;   km kt kn kl   addresses of the mask, the merges, the merge count and
;;                 the line-start bitset (0 when the model has none)

(module
  (memory (export "m") {{PAGES}})
  (global $p (export "p") (mut i32) (i32.const 0))
  (global $z (export "z") (mut i32) (i32.const 1))
  (global (export "km") i32 (i32.const {{MASK}}))
  (global (export "kt") i32 (i32.const {{MERGES}}))
  (global (export "kn") i32 (i32.const {{NMERGES}}))
  (global (export "kl") i32 (i32.const {{KL}}))

  ;; dot(a, b, n): sum of a[i] * b[i] over n f32, n a multiple of 4.
  (func $dot (param $a i32) (param $b i32) (param $n i32) (result f32)
    (local $acc v128)
    (loop $l
      (local.set $acc
        (f32x4.add (local.get $acc)
          (f32x4.mul (v128.load (local.get $a)) (v128.load (local.get $b)))))
      (local.set $a (i32.add (local.get $a) (i32.const 16)))
      (local.set $b (i32.add (local.get $b) (i32.const 16)))
      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 4)))))
    (f32.add
      (f32.add (f32x4.extract_lane 0 (local.get $acc)) (f32x4.extract_lane 1 (local.get $acc)))
      (f32.add (f32x4.extract_lane 2 (local.get $acc)) (f32x4.extract_lane 3 (local.get $acc)))))

  ;; ax(dst, src, n, a, b): dst[i] = dst[i] * b + src[i] * a, n a multiple of 4.
  (func $ax (param $dst i32) (param $src i32) (param $n i32) (param $a f32) (param $b f32)
    (loop $l
      (v128.store (local.get $dst)
        (f32x4.add
          (f32x4.mul (v128.load (local.get $dst)) (f32x4.splat (local.get $b)))
          (f32x4.mul (v128.load (local.get $src)) (f32x4.splat (local.get $a)))))
      (local.set $dst (i32.add (local.get $dst) (i32.const 16)))
      (local.set $src (i32.add (local.get $src) (i32.const 16)))
      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 4))))))

  ;; mv(w, x, y, rows, cols, acc): y[r] = (acc ? y[r] : 0) + dot(w[r], x).
  ;; Returns the address just past the matrix, which is the next tensor.
  (func $mv (param $w i32) (param $x i32) (param $y i32) (param $rows i32) (param $cols i32) (param $acc i32) (result i32)
    (local $s f32)
    (loop $l
      (local.set $s (call $dot (local.get $w) (local.get $x) (local.get $cols)))
      (if (local.get $acc)
        (then (local.set $s (f32.add (local.get $s) (f32.load (local.get $y))))))
      (f32.store (local.get $y) (local.get $s))
      (local.set $w (i32.add (local.get $w) (i32.shl (local.get $cols) (i32.const 2))))
      (local.set $y (i32.add (local.get $y) (i32.const 4)))
      (br_if $l (local.tee $rows (i32.sub (local.get $rows) (i32.const 1)))))
    (local.get $w))

  ;; rms(dst, src): dst = src / sqrt(mean(src^2) + eps) over d f32. No gain.
  (func $rms (param $dst i32) (param $src i32)
    (call $ax (local.get $dst) (local.get $src) (i32.const {{D}})
      (f32.div (f32.const 1)
        (f32.sqrt
          (f32.add
            (f32.mul (call $dot (local.get $src) (local.get $src) (i32.const {{D}})) (f32.const {{INVD}}))
            (f32.const {{EPS}}))))
      (f32.const 0)))

  ;; ex(x) = e^x for x <= 0. Range reduction to 2^k * e^r, then a degree 7
  ;; polynomial. Written out here so every engine computes identical bits.
  (func $ex (param $x f32) (result f32)
    (local $k f32)
    (local.set $x (f32.max (local.get $x) (f32.const -87)))
    (local.set $k (f32.nearest (f32.mul (local.get $x) (f32.const 1.4426950408889634))))
    (local.set $x (f32.sub (local.get $x) (f32.mul (local.get $k) (f32.const 0.6931471805599453))))
    (f32.mul
      (f32.reinterpret_i32
        (i32.shl (i32.add (i32.trunc_f32_s (local.get $k)) (i32.const 127)) (i32.const 23)))
      (f32.add (f32.const 1) (f32.mul (local.get $x)
      (f32.add (f32.const 1) (f32.mul (local.get $x)
      (f32.add (f32.const 0.5) (f32.mul (local.get $x)
      (f32.add (f32.const 0.16666667) (f32.mul (local.get $x)
      (f32.add (f32.const 0.041666668) (f32.mul (local.get $x)
      (f32.add (f32.const 0.008333334) (f32.mul (local.get $x)
      (f32.add (f32.const 0.0013888889) (f32.mul (local.get $x)
        (f32.const 0.0001984127)))))))))))))))))

  ;; sm(v, n): softmax in place over n f32.
  (func $sm (param $v i32) (param $n i32)
    (local $i i32) (local $e i32) (local $mx f32) (local $sum f32) (local $t f32)
    (local.set $e (i32.add (local.get $v) (i32.shl (local.get $n) (i32.const 2))))
    (local.set $mx (f32.const -inf))
    (local.set $i (local.get $v))
    (loop $l
      (local.set $mx (f32.max (local.get $mx) (f32.load (local.get $i))))
      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 4))) (local.get $e))))
    (local.set $i (local.get $v))
    (loop $l
      (local.set $t (call $ex (f32.sub (f32.load (local.get $i)) (local.get $mx))))
      (f32.store (local.get $i) (local.get $t))
      (local.set $sum (f32.add (local.get $sum) (local.get $t)))
      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 4))) (local.get $e))))
    (local.set $i (local.get $v))
    (loop $l
      (f32.store (local.get $i) (f32.div (f32.load (local.get $i)) (local.get $sum)))
      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 4))) (local.get $e)))))

  ;; mlp(w): X += Wfc2 * relu(Wfc1 * norm(X)). w points at fc1.
  (func $mlp (param $w i32)
    (local $j i32) (local $zero v128)
    (call $rms (i32.const {{HB}}) (i32.const {{X}}))
    (local.set $w (call $mv (local.get $w) (i32.const {{HB}}) (i32.const {{M}})
      (i32.const {{F}}) (i32.const {{D}}) (i32.const 0)))
    (local.set $j (i32.const {{M}}))
    (loop $relu
      (v128.store (local.get $j) (f32x4.max (v128.load (local.get $j)) (local.get $zero)))
      (br_if $relu
        (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 16))) (i32.const {{MEND}}))))
    (drop (call $mv (local.get $w) (i32.const {{M}}) (i32.const {{X}})
      (i32.const {{D}}) (i32.const {{F}}) (i32.const 1))))

;;#if A
  ;; la(w, cl): one attention block. w = its weights, cl = this layer's ring.
  (func $la (param $w i32) (param $cl i32)
    (local $c i32)      ;; this token's ring slot
    (local $n i32)      ;; live slots: min(p + 1, T)
    (local $h i32)      ;; byte offset of the current head inside a d-vector
    (local $hi i32)     ;; head index
    (local $j i32)
    (local $slope f32)
    (local.set $c
      (i32.add (local.get $cl)
        (i32.mul (i32.and (global.get $p) (i32.const {{TMASK}})) (i32.const {{ENT}}))))
    (local.set $n (i32.add (global.get $p) (i32.const 1)))
    (if (i32.gt_u (local.get $n) (i32.const {{T}}))
      (then (local.set $n (i32.const {{T}}))))

    ;; [q | k | v] = Wqkv * norm(X), written straight into the ring slot.
    (call $rms (i32.const {{HB}}) (i32.const {{X}}))
    (local.set $w (call $mv (local.get $w) (i32.const {{HB}}) (local.get $c)
      (i32.const {{D3}}) (i32.const {{D}}) (i32.const 0)))

    (memory.fill (i32.const {{A}}) (i32.const 0) (i32.const {{D4}}))
    (loop $head
      (local.set $slope (f32.load (i32.add (i32.const {{SLOPES}}) (i32.shl (local.get $hi) (i32.const 2)))))
      ;; S[j] = q . k_j / sqrt(dh) - slope * distance(j)
      (local.set $j (i32.const 0))
      (loop $score
        (f32.store (i32.add (i32.const {{S}}) (i32.shl (local.get $j) (i32.const 2)))
          (f32.sub
            (f32.mul (f32.const {{ISQ}})
              (call $dot
                (i32.add (local.get $c) (local.get $h))
                (i32.add
                  (i32.add (local.get $cl) (i32.mul (local.get $j) (i32.const {{ENT}})))
                  (i32.add (local.get $h) (i32.const {{D4}})))
                (i32.const {{DH}})))
            (f32.mul (local.get $slope)
              (f32.convert_i32_u
                (i32.and (i32.sub (global.get $p) (local.get $j)) (i32.const {{TMASK}}))))))
        (br_if $score
          (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 1))) (local.get $n))))
      (call $sm (i32.const {{S}}) (local.get $n))
      ;; A_head += S[j] * v_j
      (local.set $j (i32.const 0))
      (loop $mix
        (call $ax
          (i32.add (i32.const {{A}}) (local.get $h))
          (i32.add
            (i32.add (local.get $cl) (i32.mul (local.get $j) (i32.const {{ENT}})))
            (i32.add (local.get $h) (i32.const {{D8}})))
          (i32.const {{DH}})
          (f32.load (i32.add (i32.const {{S}}) (i32.shl (local.get $j) (i32.const 2))))
          (f32.const 1))
        (br_if $mix
          (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 1))) (local.get $n))))
      (local.set $hi (i32.add (local.get $hi) (i32.const 1)))
      (br_if $head
        (i32.lt_u (local.tee $h (i32.add (local.get $h) (i32.const {{DH4}}))) (i32.const {{D4}}))))

    ;; X += Wproj * A, then the MLP.
    (local.set $w (call $mv (local.get $w) (i32.const {{A}}) (i32.const {{X}})
      (i32.const {{D}}) (i32.const {{D}}) (i32.const 1)))
    (call $mlp (local.get $w)))
;;#end

;;#if R
  ;; sg(x): logistic sigmoid for any x, accurate in relative terms on both
  ;; sides, so 1 - a for a slow channel is not lost to rounding.
  (func $sg (param $x f32) (result f32)
    (local $e f32)
    (if (result f32) (f32.ge (local.get $x) (f32.const 0))
      (then (f32.div (f32.const 1) (f32.add (f32.const 1) (call $ex (f32.neg (local.get $x))))))
      (else
        (local.set $e (call $ex (local.get $x)))
        (f32.div (local.get $e) (f32.add (f32.const 1) (local.get $e))))))

  ;; silu(x) = x * sigmoid(x)
  (func $silu (param $x f32) (result f32)
    (f32.mul (local.get $x) (call $sg (local.get $x))))

  ;; vma(dst, a, b, n): dst[i] += a[i] * b[i], n a multiple of 4.
  (func $vma (param $dst i32) (param $a i32) (param $b i32) (param $n i32)
    (loop $l
      (v128.store (local.get $dst)
        (f32x4.add (v128.load (local.get $dst))
          (f32x4.mul (v128.load (local.get $a)) (v128.load (local.get $b)))))
      (local.set $dst (i32.add (local.get $dst) (i32.const 16)))
      (local.set $a (i32.add (local.get $a) (i32.const 16)))
      (local.set $b (i32.add (local.get $b) (i32.const 16)))
      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 4))))))

  ;; lr(w, st): one recurrent block. w = its weights, st = this layer's
  ;; state: [s | u(t-3) | u(t-2) | u(t-1)], d f32 each.
  (func $lr (param $w i32) (param $st i32)
    (local $wc i32) (local $c i32) (local $e i32) (local $zz f32) (local $sp i32)
    (call $rms (i32.const {{HB}}) (i32.const {{X}}))
    ;; [u | g] = Win * norm(X)
    (local.set $w (call $mv (local.get $w) (i32.const {{HB}}) (i32.const {{UG}})
      (i32.const {{D2}}) (i32.const {{D}}) (i32.const 0)))
    ;; UC = tap0 * u(t-3) + tap1 * u(t-2) + tap2 * u(t-1) + tap3 * u
    (local.set $wc (local.get $w))
    (local.set $w (i32.add (local.get $w) (i32.const {{D16}})))
    (memory.fill (i32.const {{UC}}) (i32.const 0) (i32.const {{D4}}))
    (call $vma (i32.const {{UC}}) (local.get $wc) (i32.add (local.get $st) (i32.const {{D4}})) (i32.const {{D}}))
    (call $vma (i32.const {{UC}}) (i32.add (local.get $wc) (i32.const {{D4}})) (i32.add (local.get $st) (i32.const {{D8}})) (i32.const {{D}}))
    (call $vma (i32.const {{UC}}) (i32.add (local.get $wc) (i32.const {{D8}})) (i32.add (local.get $st) (i32.const {{D12}})) (i32.const {{D}}))
    (call $vma (i32.const {{UC}}) (i32.add (local.get $wc) (i32.const {{D12}})) (i32.const {{UG}}) (i32.const {{D}}))
    ;; Shift the conv inputs: u(t-2), u(t-1), u move down one slot.
    (memory.copy (i32.add (local.get $st) (i32.const {{D4}})) (i32.add (local.get $st) (i32.const {{D8}})) (i32.const {{D8}}))
    (memory.copy (i32.add (local.get $st) (i32.const {{D12}})) (i32.const {{UG}}) (i32.const {{D4}}))
    ;; Z = Wgup * (Wgdown * norm(X)), the input-dependent part of the decay gate.
    (local.set $w (call $mv (local.get $w) (i32.const {{HB}}) (i32.const {{GD}})
      (i32.const {{R}}) (i32.const {{D}}) (i32.const 0)))
    (local.set $w (call $mv (local.get $w) (i32.const {{GD}}) (i32.const {{Z}})
      (i32.const {{D}}) (i32.const {{R}}) (i32.const 0)))
    ;; Per channel: a = sg(z + bias), s = a * s + (1 - a) * silu(UC).
    (local.set $c (i32.const 0))
    (loop $ch
      (local.set $zz (f32.add (f32.load (i32.add (i32.const {{Z}}) (local.get $c)))
                              (f32.load (i32.add (i32.const {{DBIAS}}) (local.get $c)))))
      (local.set $sp (i32.add (local.get $st) (local.get $c)))
      (f32.store (local.get $sp)
        (f32.add
          (f32.mul (call $sg (local.get $zz)) (f32.load (local.get $sp)))
          (f32.mul (call $sg (f32.neg (local.get $zz)))
                   (call $silu (f32.load (i32.add (i32.const {{UC}}) (local.get $c)))))))
      (br_if $ch (i32.lt_u (local.tee $c (i32.add (local.get $c) (i32.const 4))) (i32.const {{D4}}))))
    ;; A = norm(s) * silu(g)
    (call $rms (i32.const {{A}}) (local.get $st))
    (local.set $c (i32.const 0))
    (loop $gate
      (local.set $e (i32.add (i32.const {{A}}) (local.get $c)))
      (f32.store (local.get $e)
        (f32.mul (f32.load (local.get $e))
          (call $silu (f32.load (i32.add (i32.const {{UG}}) (i32.add (local.get $c) (i32.const {{D4}})))))))
      (br_if $gate (i32.lt_u (local.tee $c (i32.add (local.get $c) (i32.const 4))) (i32.const {{D4}}))))
    ;; X += Wout * A, then the MLP.
    (local.set $w (call $mv (local.get $w) (i32.const {{A}}) (i32.const {{X}})
      (i32.const {{D}}) (i32.const {{D}}) (i32.const 1)))
    (call $mlp (local.get $w)))
;;#end

  ;; Unpack every tensor: two signed nibbles per byte -> two scaled f32.
  ;; Set the sampling mask to 1 for every token.
  (func $init
    (local $t i32) (local $src i32) (local $dst i32) (local $n i32) (local $b i32) (local $s f32)
    (local.set $src (i32.const {{PACKED}}))
    (local.set $dst (i32.const {{W0}}))
    (loop $tensor
      (local.set $s (f32.load (local.get $t)))
      (local.set $n (i32.load offset=4 (local.get $t)))
      (loop $l
        (local.set $b (i32.load8_s (local.get $src)))
        (f32.store (local.get $dst)
          (f32.mul (local.get $s)
            (f32.convert_i32_s (i32.shr_s (i32.shl (local.get $b) (i32.const 28)) (i32.const 28)))))
        (f32.store offset=4 (local.get $dst)
          (f32.mul (local.get $s)
            (f32.convert_i32_s (i32.shr_s (local.get $b) (i32.const 4)))))
        (local.set $src (i32.add (local.get $src) (i32.const 1)))
        (local.set $dst (i32.add (local.get $dst) (i32.const 8)))
        (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
      (br_if $tensor
        (i32.lt_u (local.tee $t (i32.add (local.get $t) (i32.const 8))) (i32.const {{TABLE_END}}))))
    (local.set $t (i32.const {{MASK}}))
    (loop $m
      (f32.store (local.get $t) (f32.const 1))
      (br_if $m (i32.lt_u (local.tee $t (i32.add (local.get $t) (i32.const 4))) (i32.const {{MASK_END}})))))
  (start $init)

  ;; fw(token): X = embedding row, then every layer of depth. A new context
  ;; (p = 0) clears the recurrent state first.
  (func $fw (param $tok i32)
;;#if R
    (if (i32.eqz (global.get $p))
      (then (memory.fill (i32.const {{RSTATE}}) (i32.const 0) (i32.const {{RSTATE_BYTES}}))))
;;#end
    (memory.copy (i32.const {{X}})
      (i32.add (i32.const {{EOFF}}) (i32.mul (local.get $tok) (i32.const {{D4}})))
      (i32.const {{D4}}))
{{STACK}}
    (global.set $p (i32.add (global.get $p) (i32.const 1))))

  (func (export "f") (param $tok i32)
    (call $fw (local.get $tok)))

  ;; s(token, temperature): run one token through the model, sample the next
  ;; from probability * mask. If the mask leaves nothing, the mask is ignored.
  (func (export "s") (param $tok i32) (param $temp f32) (result i32)
    (local $j i32) (local $last i32) (local $u f32) (local $tot f32) (local $w f32) (local $r i32) (local $free i32)
    (call $fw (local.get $tok))

    ;; Logits = E * norm(X). The output head is the embedding matrix.
    (call $rms (i32.const {{HB}}) (i32.const {{X}}))
    (drop (call $mv (i32.const {{EOFF}}) (i32.const {{HB}}) (i32.const {{LG}})
      (i32.const {{V}}) (i32.const {{D}}) (i32.const 0)))
    (call $ax (i32.const {{LG}}) (i32.const {{LG}}) (i32.const {{V4}})
      (f32.div (f32.const 1) (local.get $temp)) (f32.const 0))
    (call $sm (i32.const {{LG}}) (i32.const {{V}}))

    ;; Total weight under the mask.
    (local.set $j (i32.const 0))
    (loop $sum
      (local.set $tot (f32.add (local.get $tot)
        (f32.mul (f32.load (i32.add (i32.const {{LG}}) (local.get $j)))
                 (f32.load (i32.add (i32.const {{MASK}}) (local.get $j))))))
      (br_if $sum (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 4))) (i32.const {{V4B}}))))
    (if (f32.le (local.get $tot) (f32.const 0))
      (then (local.set $free (i32.const 1)) (local.set $tot (f32.const 1))))

    ;; xorshift32, top 24 bits -> u in [0, tot).
    (local.set $r (global.get $z))
    (local.set $r (i32.xor (local.get $r) (i32.shl (local.get $r) (i32.const 13))))
    (local.set $r (i32.xor (local.get $r) (i32.shr_u (local.get $r) (i32.const 17))))
    (local.set $r (i32.xor (local.get $r) (i32.shl (local.get $r) (i32.const 5))))
    (global.set $z (local.get $r))
    (local.set $u (f32.mul (local.get $tot)
      (f32.mul (f32.convert_i32_u (i32.shr_u (local.get $r) (i32.const 8))) (f32.const 5.9604645e-08))))

    ;; Walk the weighted cumulative distribution until it passes u.
    (local.set $j (i32.const 0))
    (block $done
      (loop $pick
        (local.set $w (f32.load (i32.add (i32.const {{LG}}) (i32.shl (local.get $j) (i32.const 2)))))
        (if (i32.eqz (local.get $free))
          (then (local.set $w (f32.mul (local.get $w)
            (f32.load (i32.add (i32.const {{MASK}}) (i32.shl (local.get $j) (i32.const 2))))))))
        (if (f32.gt (local.get $w) (f32.const 0))
          (then
            (local.set $last (local.get $j))
            (local.set $u (f32.sub (local.get $u) (local.get $w)))
            (br_if $done (f32.lt (local.get $u) (f32.const 0)))))
        (br_if $pick (i32.lt_u (local.tee $j (i32.add (local.get $j) (i32.const 1))) (i32.const {{V}})))))
    (local.get $last)))
