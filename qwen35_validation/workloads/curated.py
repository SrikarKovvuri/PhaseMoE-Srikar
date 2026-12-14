"""The first 24 independent items are reusable Phase 2 prompts. Last 16 are new."""

# ruff: noqa: E501 -- prompts are stored verbatim
from cross_hardware_validation.workloads.serving import SHORT

CATEGORIES = (
    "facts math coding prose coding reasoning prose facts coding math prose facts "
    "prose coding math coding reasoning facts math coding reasoning prose facts coding "
    "math coding prose reasoning "
    "facts math reasoning coding prose facts math coding "
    "reasoning facts coding prose math reasoning coding facts"
).split()

PROMPTS = (
    SHORT
    + """
Three rectangular parcels of land with areas 14, 20 and 35 square meters share a corner. The long side of each parcel has the length of a side on another parcel. Work out whether whole-number side lengths can explain all three areas using exactly three distinct lengths. Explain your conclusion to a surveyor using a small diagram or a table.

A file of measurements arrives sorted by station and then by date. In Go, write a streaming routine that emits the first measurement after any seven-day gap for that station. The first record for a station has no predecessor. Dates are in local calendar days. Show how your code handles duplicate dates and crossing the end of a month.

The postcard on my desk shows a tiny lighthouse at low tide, a bicycle propped against the railing, and a trail of wet boot prints. Write its reverse side from a traveler to a friend who has never seen the coast. Let the author mention one odd detail that changes the reader’s interpretation of the scene.

Four people have identical red bags and leave them at a coat check. The attendant mixes up the labels and returns one bag at random to each person. Someone claims exactly three people might get the right bag. Test that claim, list all possible numbers of correct returns, and explain how you know the list is complete.

Why does a steel spoon feel colder than a wooden spoon that has been in the same drawer all night? Describe the short interval after someone first touches each object and the temperature an accurate thermometer would measure beforehand. Use the same idea to explain why a metal bench feels especially hot in afternoon sunlight.

A commuter can pay seven coins for a single trip or buy a book of ten tickets for fifty coins. Every unused ticket disappears on the last day of the month. Produce a short rule for minimizing the cost of any whole number of trips. Apply it to a month with nineteen trips and to a month with thirty-two.

Four market stalls face a courtyard. The baker is across from the florist and to the left of the painter when viewed from the center. The bookseller faces the west entrance. Which of these clues determines a unique position? State any assumptions about the word left and list a second seating plan if the clues still allow one.

In Julia, how can I rotate a square matrix clockwise by ninety degrees without allocating another matrix? Include the index mapping and a worked example for a three-by-three grid. Explain how you would detect an accidentally reversed direction in a test even when the matrix happens to be symmetric across the main diagonal.

Turn the following details into a note for a community theater program. An actor doubles as the sound designer. The scenery was built from discarded crates gathered at a farmers’ market. An audience member supplied the antique telephone. Credit all three contributions in a warm voice and end on a sentence about the curtain rising, without suggesting that anyone donated money.

What happens to a raindrop after it lands near the top of a forested mountain? Compare a path that takes it quickly into a stream with a path that keeps it underground for years. Name the stores of water along each path and describe why the stream can still flow on a sunny day.

Imagine a square of paper whose side length is eight centimeters. Cut out a square from each corner and fold up the sides to make an open box. The cut size must be a whole number of centimeters. Find which cut size gives the greatest volume. Explain why a cut larger than half the original side fails.

My team uses a spreadsheet to track weekly reading goals. Give me a formula that returns the longest continuous run of weeks in which the goal was met, using only the two columns of actual and target page counts. Treat a missing value as an interruption and explain what happens when every recorded week falls short.

Two identical clocks stand on opposite walls of a hall. One gains five minutes every hour and one loses four. Both show noon correctly just once before an afternoon concert. Without using a phone, a musician notices the clocks disagree by eighteen minutes. Explain how to recover the correct time while ruling out any ambiguity from the twelve-hour dial.

Sound carries across a lake especially clearly on some calm mornings. Explain to a curious camper how changes in air temperature with height affect the path of the sound. Discuss wind and background noise as other possible explanations. Describe a comparison that could help separate these effects using listening positions at different heights.

I have an immutable sequence of integers in Scala. Implement a function that splits the sequence into consecutive runs of nondecreasing values and returns the starting position and length of each run. Treat equal neighbors consistently, use zero-based indexes and demonstrate what the function returns on empty input and on two equal values followed by a smaller one.

Compose a short speech that a newly elected president of a chess club could give at the first meeting after a long break. Welcome students who know only the names of the pieces. Suggest a simple way to pair students of different experience levels and give returning players a reason to look forward to the new season.

On a hexagonal board there are six labeled corners. Pick three different corners uniformly without replacement. What fraction of possible triangles have a side passing through the center of the board? Assume a regular hexagon and count a triangle only once. Show your count using the pairs of opposite vertices and verify the denominator.

Every drawer in a cabinet has a different label, but the curator knows exactly two of the labels were swapped. There are eight drawers in a single row and the objects inside clearly identify their rightful labels. Find the maximum number of drawers the curator must open to locate the swap, explaining why the last drawer in your strategy is necessary.

An R data frame holds one record per customer visit with columns for weekday, hour and duration. Write a tidyverse pipeline to find the median duration for each weekday while retaining weekdays with no visits. Give a second version using only base R and explain how you would make sure both methods order the days consistently.

Describe how plants on a shaded woodland floor can flower before the trees above them have grown all their leaves. Include the roles of stored energy and seasonal changes in light. Suggest one observation a group of pupils could record weekly in the same patch of woodland and one reason the flowering date could vary between years.
""".strip().split("\n\n")
)

assert len(PROMPTS) == len(CATEGORIES) == 44
