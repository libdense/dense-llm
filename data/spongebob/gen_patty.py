#!/usr/bin/env python3
"""Generates short, self-consistent Krabby Patty scenes for the local test.

Every line is original template text. Each scene follows one plot: an
order with a modifier, the cooking steps (which obey the modifier), at most
one complication, and the delivery. The customer's name and the modifier
stay consistent from the title to the last line, which is what
check_patty.py measures in samples from the trained model.

With --ticket, a ticket line restating the customer and the modifier is
written after the order, after every few steps and before the delivery, so
no fact the model needs is more than a few lines back.

Usage:
  python3 data/spongebob/gen_patty.py --out data/spongebob/patty-ticket --count 3000 --ticket
  python3 data/spongebob/gen_patty.py --out data/spongebob/patty-plain --count 3000 --names shared
"""
import argparse
import os
import random

# Every name starts with a different letter: a small model copies a name
# reliably by its first letter long before it learns to copy whole names.
UNIQUE_INITIALS = [
    "Bill", "Dot", "Earl", "Fred", "Gus", "Harold", "Irma", "June", "Lou", "Mable",
    "Nancy", "Otis", "Pete", "Rita", "Sally", "Tom", "Vera", "Walt",
]

# The cast of runs 1 to 3, where several names share an initial (Fred,
# Frank, Flo; Mable, Martha; Harold, Hank; Earl, Edna).
SHARED_INITIALS = [
    "Harold", "Nancy", "Fred", "Mable", "Tom", "Rita", "Earl", "Dot", "Gus", "Lou",
    "Martha", "Bill", "Sally", "Frank", "Edna", "Walt", "June", "Hank", "Flo", "Otis",
]
CUSTOMERS = UNIQUE_INITIALS

TIMES = ["Morning", "Lunchtime", "Early afternoon", "Late afternoon", "Evening", "Closing time"]
ROOMS = [
    "The dining room is packed.",
    "The dining room is half empty.",
    "The dining room is quiet.",
    "A long line stretches to the door.",
    "Rain taps on the portholes.",
    "Sunlight pours through the portholes.",
]

# Modifier name as said in the order -> what changes in the steps.
MODIFIERS = {
    "plain": {},
    "no pickles": {"pickles": 0},
    "extra pickles": {"pickles": 4},
    "extra cheese": {"cheese": 2},
    "no onions": {"onions": False},
    "no tomato": {"tomato": False},
    "double patty": {"patties": 2},
    "extra sauce": {"sauce": 2},
}


def pick(rng, *options):
    return rng.choice(options)


def steps(rng, mod):
    """Cooking lines in a fixed order, obeying the modifier."""
    m = dict(patties=1, pickles=2, cheese=1, onions=True, tomato=True, sauce=1)
    m.update(MODIFIERS[mod])
    out = []
    for i in range(m["patties"]):
        if i == 0:
            out.append(pick(rng,
                            "SPONGEBOB: First, the patty goes on the grill.",
                            "(SpongeBob slaps a patty onto the grill. It sizzles.)",
                            "SPONGEBOB: Patty on the grill. Listen to that sizzle."))
        else:
            out.append(pick(rng,
                            "SPONGEBOB: And a second patty, for the double.",
                            "(SpongeBob slaps a second patty next to the first.)"))
        out.append(pick(rng,
                        "(He flips the patty high in the air and catches it.)",
                        "SPONGEBOB: Flip! Golden brown on both sides.",
                        "(He flips the patty with a quick twist of the spatula.)"))
    out.append(pick(rng,
                    "SPONGEBOB: Bottom bun, nice and toasty.",
                    "(He sets the bottom bun on the plate.)"))
    out.append("SPONGEBOB: Patty on the bun." if m["patties"] == 1 else
               "SPONGEBOB: Both patties on the bun, one on top of the other.")
    if m["sauce"] == 1:
        out.append(pick(rng,
                        "SPONGEBOB: A swirl of ketchup. A swirl of mustard.",
                        "(He adds one swirl of ketchup and one swirl of mustard.)"))
    else:
        out.append(pick(rng,
                        "SPONGEBOB: Extra sauce. Two swirls of ketchup, two swirls of mustard.",
                        "(He adds two swirls of ketchup and two swirls of mustard.)"))
    if m["pickles"] == 0:
        out.append(pick(rng,
                        "SPONGEBOB: No pickles today. Sorry, pickles.",
                        "(He reaches for the pickle jar, stops, and puts it back.)"))
    elif m["pickles"] == 2:
        out.append(pick(rng,
                        "SPONGEBOB: Two pickles, side by side.",
                        "(He lays down two pickles.)"))
    else:
        out.append(pick(rng,
                        "SPONGEBOB: Extra pickles. One, two, three, four.",
                        "(He lays down four pickles in a square.)"))
    if m["onions"]:
        out.append(pick(rng,
                        "SPONGEBOB: A sprinkle of onions.",
                        "(He sprinkles chopped onions on top.)"))
    else:
        out.append(pick(rng,
                        "SPONGEBOB: Hold the onions.",
                        "(He slides the onion bowl out of the way.)"))
    out.append(pick(rng,
                    "SPONGEBOB: One crisp leaf of lettuce.",
                    "(He adds a leaf of lettuce.)"))
    if m["cheese"] == 1:
        out.append(pick(rng,
                        "SPONGEBOB: One slice of cheese.",
                        "(He lays one slice of cheese on top.)"))
    else:
        out.append(pick(rng,
                        "SPONGEBOB: Extra cheese. Two slices.",
                        "(He lays two slices of cheese on top.)"))
    if m["tomato"]:
        out.append(pick(rng,
                        "SPONGEBOB: A slice of tomato.",
                        "(He adds a slice of tomato.)"))
    else:
        out.append(pick(rng,
                        "SPONGEBOB: No tomato for this one.",
                        "(He skips the tomato.)"))
    out.append(pick(rng,
                    "SPONGEBOB: And the top bun. Perfect.",
                    "(He sets the top bun on with both hands.)"))
    return out


def complication(rng, name, mod):
    kind = rng.choice(["none", "none", "patrick", "krabs", "plankton", "buns", "squidward"])
    if kind == "patrick":
        return [
            "(Patrick's face appears at the kitchen window.)",
            "PATRICK: Is that one for me?",
            f"SPONGEBOB: No, Patrick. This one is for {name}.",
            pick(rng, "PATRICK: Can I smell it?", "PATRICK: Can I watch?"),
            "SPONGEBOB: You can watch, buddy.",
        ]
    if kind == "krabs":
        if mod in ("extra cheese", "extra pickles", "extra sauce", "double patty"):
            return [
                "(Mr. Krabs leans in the doorway.)",
                f"MR. KRABS: Easy, boy. {mod.capitalize()} costs money.",
                f"SPONGEBOB: {name} paid for {mod}, Mr. Krabs.",
                "MR. KRABS: (smiling) Then carry on.",
            ]
        return [
            "(Mr. Krabs leans in the doorway.)",
            "MR. KRABS: Not too much ketchup, boy. Ketchup costs money.",
            "SPONGEBOB: Just the right amount, Mr. Krabs.",
        ]
    if kind == "plankton":
        return [
            "(A tiny shadow creeps along the counter.)",
            "PLANKTON: At last, a Krabby Patty for science!",
            "(SpongeBob flicks him out the window with the spatula.)",
            "SPONGEBOB: Not today, Plankton.",
        ]
    if kind == "buns":
        return [
            "SPONGEBOB: Oh no, we are out of buns!",
            "(He runs to the storeroom and comes back with a fresh bag.)",
            "SPONGEBOB: Crisis averted.",
        ]
    if kind == "squidward":
        return [
            "SQUIDWARD: (through the window) Is it done yet? The customer is staring at me.",
            "SPONGEBOB: Perfection takes time, Squidward.",
        ]
    return []


def ticket(name, mod):
    return f"(The ticket on the rail reads: {name.upper()}, {mod.upper()}.)"


def with_tickets(body, name, mod, every=3):
    """Inserts a ticket line after every `every` lines of the cooking steps."""
    out = []
    for i, line in enumerate(body):
        if i and i % every == 0:
            out.append(ticket(name, mod))
        out.append(line)
    return out


def scene(rng, tickets=False):
    name = rng.choice(CUSTOMERS)
    mod = rng.choice(list(MODIFIERS))
    order = "One Krabby Patty" + ("" if mod == "plain" else f", {mod},")
    lines = [
        f"TITLE: A Krabby Patty for {name}",
        "",
        f"[The Krusty Krab. {rng.choice(TIMES)}. {rng.choice(ROOMS)}]",
        "",
        f"{name.upper()}: {pick(rng, 'One Krabby Patty', 'I would like a Krabby Patty', 'A Krabby Patty, please')}"
        + ("." if mod == "plain" else f", {mod}."),
        f"SQUIDWARD: {pick(rng, 'Order up.', 'Fine.', 'Wonderful.')} {order} for {name}.",
        f"SPONGEBOB: {order} for {name}, coming right up!",
    ]
    body = steps(rng, mod)
    extra = complication(rng, name, mod)
    if extra:
        at = rng.randint(1, len(body) - 2)
        body = body[:at] + extra + body[at:]
    if tickets:
        body = [ticket(name, mod)] + with_tickets(body, name, mod) + [ticket(name, mod)]
    lines += body
    lines += [
        "(SpongeBob slides the plate through the window.)",
        f"SPONGEBOB: Order up! {order} for {name}!",
        f"{name.upper()}: (taking a bite) "
        + pick(rng, "Delicious.", "Just how I like it.", "Perfect, as always.",
               "Mmm. Worth the wait.", "Best patty in the sea."),
        pick(rng,
             "MR. KRABS: Another happy customer. Another happy dollar.",
             "SPONGEBOB: Another patty, another smile.",
             "SQUIDWARD: Next."),
        "",
        "THE END",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ticket", action="store_true", help="restate the order on a ticket line every few steps")
    ap.add_argument("--names", choices=["unique", "shared"], default="unique",
                    help="unique first letters (run 4), or the cast of runs 1 to 3")
    args = ap.parse_args()
    global CUSTOMERS
    CUSTOMERS = UNIQUE_INITIALS if args.names == "unique" else SHARED_INITIALS
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    seen, n = set(), 0
    while n < args.count:
        s = scene(rng, args.ticket)
        if s in seen:
            continue
        seen.add(s)
        n += 1
        with open(os.path.join(args.out, f"{n:04d}.txt"), "w") as fh:
            fh.write(s)
    print(f"wrote {n} scenes to {args.out}")


if __name__ == "__main__":
    main()
