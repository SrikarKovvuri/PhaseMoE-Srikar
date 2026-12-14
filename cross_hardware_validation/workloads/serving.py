"""Independent natural-language requests. No measurements inform prompt selection."""

# ruff: noqa: E501 -- paragraphs below are verbatim benchmark inputs
import random

# Each paragraph is one independent completion prompt. Semantically similar requests
# appear only in the separate sensitivity control.
SHORT = """
Why do most of the stars in a photograph of the night sky look white when astronomers describe them as red, orange or blue? Explain what changes between looking with your eyes, taking a long exposure and studying a spectrum. Include one observation a beginner could make from a city park without buying any new equipment. Mention why city light pollution matters.

A bakery sells two kinds of rolls. Each oat roll needs 120 grams of flour and eight minutes in a small oven. A rye roll needs 150 grams and six minutes. Given three kilograms of flour and two hours of oven time, find the largest possible number of rolls when at least five of each kind are required. Show the reasoning.

Write a short Python function that merges two sorted event streams without loading them into memory. Each event has a timestamp and an arbitrary payload. Equal timestamps should preserve original order, with events from the first stream coming first. Include an example with empty input, a duplicate timestamp and a payload that cannot be compared with another payload.

Summarize this update in two sentences for volunteers. We finished installing the garden beds on Thursday. Compost and hand tools arrive Tuesday morning. The school has offered a room for Saturday in case of rain, so planting day will go ahead either way. The tool library still needs two people to help inventory donated equipment before the first group arrives.

Convert these observations into a JSON array of objects with stable field names, ISO dates and numeric counts. The first count was ten swifts at the south bridge on May 4, 2024. Two days later a second observer counted thirteen there and six along the old canal. Omit any location and date combination that was never measured.

At a neighborhood library, people return books at different times and each item must be checked before going back on the shelf. Describe how a queue forms even if the average number of returns per hour is below the average number staff can process. Give a concrete numerical example and two ways to make waiting times less variable. Imagine the library is busiest just after school.

I am writing a story set in a train station that closes for the final time tonight. Draft the opening scene through the eyes of the woman who has polished the brass clock there every morning for thirty years. Use at least one specific sound and one small physical gesture to convey her feelings without naming the emotion directly. Give the station an invented place name.

How can you tell whether a map projection preserves area or angles by looking at a set of small circles drawn on the globe and then transferred to the map? Explain the test and suggest a suitable projection for comparing the amount of forest cover across countries. Include a reason the same projection might be poor for navigation. Assume the reader is new to geography.

Design a relational database query for a table of museum visits with visitor_id, gallery_id and visited_at. For each calendar month, list the three galleries with the highest number of distinct visitors, including ties for third place. Use PostgreSQL syntax, explain which ranking function you chose and point out how the timezone of each visit affects the answer.

A box contains seven green tiles and five yellow tiles. Draw three tiles uniformly at random without replacement. Given that the first two tiles have different colors, calculate the chance that the third tile is green. Explain why the order of the first two colors does or does not matter and verify the answer by counting possible sequences.

Please turn this walk description into numbered directions with estimated walking times between landmarks. Start at the fountain and walk north for five minutes to the clock tower. Follow the red brick wall east for three minutes, then cross the footbridge. The market entrance is another two minutes beyond the bridge. On Sundays only, the market is reached through an entrance one minute farther east.

Explain how a recording engineer can use two microphones to estimate the direction a moving bicycle came from. Work through the relationship between the separation of the microphones and the delay between the signals. Name an ambiguity left by this measurement and explain how a third microphone could resolve it on a flat street. Use an example with round numbers and ordinary units.

Rewrite the following note for families in plain language and suggest a short subject line. The science fair will be held in the gym on Friday from four to six. Participants should register at the front desk by three thirty and bring a water bottle. Extension cords will be provided, but the venue cannot supply additional display boards after Wednesday.

In JavaScript, implement a debounced search box that fetches matching book titles from a local catalog after the user stops typing for three hundred milliseconds. Handle a slowly returning older request without replacing newer results. Include a small example of how the event handler attaches to an input and explain how you would test the order of the responses.

Suppose a circular pond has a radius of ten meters. A path of constant width surrounds it. The path covers exactly half as much area as the pond itself. Find the width of the path in meters, first as an exact expression and then to the nearest centimeter. Check your answer by substituting it back into the area formula.

Generate a compact CSV table comparing three imaginary research expeditions. In 2018 the Aurora team surveyed twelve reefs over six days. The Kelp team surveyed eight reefs over four days in 2020. The Tide team returned in 2023 and surveyed twenty reefs in eight days. Include a calculated reefs per day column and do not include commentary outside the table.

A friend says that opening the refrigerator door in a closed kitchen will cool the room on a hot afternoon. Explain where the energy goes, including the role of the motor and the coils behind the appliance. Draw a simple energy balance in words and describe an experiment that could distinguish the immediate local effect from the long term result.

Compare a public archive organized by subject with one organized by the agency that created each record. Show how a historian researching the construction of a bridge might approach each system differently. Explain one way to preserve the original arrangement while still helping a reader discover relevant material spread across several collections. Finish with a suggested heading for the archive catalog.

A community choir can rehearse on Monday, Wednesday or Friday evening. Of thirty members, eighteen prefer Monday, sixteen prefer Wednesday and twelve prefer Friday. Some people chose more than one day. Determine the least possible number of members who chose at least two evenings. Explain the counting argument and construct one example that achieves the bound.

In a small program written in Rust, parse a text file where each line contains a city name and a temperature separated by a tab. Return the average temperature for each city while reporting malformed lines with their original line number. Explain how you handle blank lines, missing values and city names that contain spaces. Include one example row with a decimal temperature.

Produce a timeline from the following field notes. The first excavation began in April 1982. Two seasons later the east wall was exposed. The map of the settlement appeared in a journal in 1991. In September 1997 the team reopened the site and identified a second entrance. Mark approximate dates clearly and explain any assumptions about the length of a field season.

Write a brief radio script introducing a piece of music to listeners who do not read sheet music. Explain the difference between a recurring bass line and a repeated melody using an everyday analogy. Describe something a listener could count or hum to recognize the bass line when the instruments playing above it change. Keep the pace relaxed and the language simple.

What is the difference between a comet, an asteroid and a meteor as those terms are used by astronomers? Give an example of how a piece of material from one object can become part of another phenomenon. Mention one observation that can be misleading when trying to classify an object by its appearance alone. Keep the explanation suitable for readers in middle school.

Create a YAML document describing an exhibition with two rooms and a shared opening date. The room named Harbor contains four paintings and one sculpture. The room named Orchard contains six photographs. Both open on August 12, 2025. Include a list of media for each room, a numeric work count, and a single field giving the total number of works.
""".strip().split("\n\n")

CHECK = [
    "What are the first three prime numbers and why?",
    "Write a Python expression for the sum of all squares up to ten.",
    "Give a one paragraph description of a salt marsh at dawn.",
    "In plain English explain how a sundial works.",
    "Translate the word violet into French and Spanish.",
    "How many minutes are in two and a half hours?",
    "Name three common components of an electric piano.",
    "Format the numbers nine, six and three as a JSON array.",
]

# Original fictional records with separate project details, tasks and measurements.
TOPICS = [
    ("a canoe rental", "boats checked out", "wind speed", "Explain the busiest period."),
    ("a seed exchange", "envelopes collected", "volunteers", "Recommend staffing changes."),
    ("a music festival", "tickets sold", "performers", "Summarize the main trends."),
    ("a mountain trail", "walkers", "temperature", "Identify surprising observations."),
    ("a market stall", "loaves sold", "customers", "Prepare a stock planning note."),
    ("a language school", "lessons delivered", "tutors", "Suggest a timetable."),
    ("a museum", "admissions", "galleries open", "Report the three highest counts."),
    ("a beach survey", "nests", "tide level", "List the days requiring follow-up."),
    ("a cinema", "viewers", "screenings", "Write a brief for the director."),
    ("a recycling depot", "bales sorted", "workers", "Assess variation in output."),
    ("a bookmobile", "loans", "stops", "Find the largest day-to-day increase."),
    ("a bakery", "cakes", "batches", "Compute the average per batch."),
    ("a skating rink", "skaters", "coaches", "Recommend two schedule changes."),
    ("a bicycle shop", "repairs", "mechanics", "Describe how demand varied."),
    ("a planetarium", "visitors", "shows", "Produce a three-row summary table."),
    ("a ferry service", "passengers", "sailings", "Find the quietest days."),
]


def long_prompt(i):
    topic, event, covariate, question = TOPICS[i]
    rng = random.Random(4096 + i)
    text = [f"Field log from {topic}. {question} Use only the entries below."]
    for day in range(1, 23):
        count, other = rng.randrange(40, 360), rng.randrange(3, 14)
        text.append(
            f"On day {day}, we recorded {count} {event}. "
            f"The daily register gives the following figure for {covariate}: {other}."
        )
    text.append("Quote actual counts to support your answer. " + question)
    return "\n".join(text)


def requests(family, c, rep, n):
    """Return a deterministic per-arm request trace with arrival offsets in seconds."""
    rng = random.Random(901 + rep)
    short = rng.sample(SHORT, len(SHORT))
    long = rng.sample(range(len(TOPICS)), len(TOPICS))
    rows, arrival = [], 0.0
    for i in range(n):
        if family == "decode":
            prompt, tokens = short[i], 256
        elif family == "long":
            prompt, tokens = long_prompt(long[i]), 128
        elif family == "mixed":
            prompt = long_prompt(long[i]) if i % 4 == 1 else short[i]
            tokens = [112, 48, 192, 96, 128, 64, 160, 32][i % 8]
            if i:
                arrival += [0.044, 0.13, 0.011, 0.065, 0.020, 0.18][i % 6] * (2 / c)
        elif family == "similar":
            prompt = f"Explain how to convert {12 + i * 7} kilometers to meters in simple steps."
            tokens = 96
        elif family == "check":
            prompt, tokens = CHECK[i], 12
        elif family == "warm":
            prompt, tokens = f"Describe a forest with {10 + i} trees in autumn.", 12
        else:
            raise ValueError(family)
        rows.append(dict(id=f"{family}-{c}-{rep}-{i}", text=prompt, n=tokens, at=round(arrival, 5)))
    return rows
