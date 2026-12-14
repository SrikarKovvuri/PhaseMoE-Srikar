"""Capture a second cohort with varied request endings before inspecting confirmation results."""

import argparse
from pathlib import Path

from retest_vllm import capture as original

PROMPTS = [
    "The abbreviation for the element sodium on a periodic table is",
    "A grocery store marks a twelve dollar apple pie down by half. I would pay",
    "Translate the word 'book' into Spanish. Give the Spanish word only:",
    "She opened the kitchen cupboard and reached for a",
    "Complete this Python expression to count characters in a string: n =",
    "Imagine landing on a beach at sunrise. Describe one sound in six words.",
    "A JSON array starts with what opening punctuation? The opening character is",
    "East and west are opposites. The opposite of north is",
    "A violinist draws the bow over which part of the instrument? The",
    "My team needs an SQL keyword to group rows with a shared value. Write the clause:",
    "Write the first line of a thank-you note to a volunteer firefighter.",
    "Convert one hundred and twenty minutes to hours. The answer is",
    "Continue this French sentence: Après le déjeuner, je vais à la",
    "On a chessboard the piece shaped like a horse is called a",
    "The detective whispered to the empty room, then slowly reached into his",
    "In a shell, the command that displays the contents of a text file is",
    "List two reasons people use a bicycle to commute. First,",
    "A URL for a secure web connection usually begins with the scheme",
    "In the sentence 'Amira sings beautifully', the adverb is",
    "Five friends share fifteen oranges equally. Each friend receives",
    "At the end of the night, the astronomer switched off the telescope and",
    "Which country uses the yen as its currency? Answer with the country:",
    "Complete the Python conditional: if count is equal to zero, the test is count",
    "In a haiku about a foggy harbor, write the opening line only.",
    "A jar contains red beads and no other objects. A bead drawn at random must be",
    "Finish the greeting for an informal email to a colleague named Mira: Hi",
    "How many degrees are in a right angle? The number is",
    "Translate 'thank you' into German. The customary phrase is",
    "A gardener examining damage from last night's frost found the young leaves",
    "In HTML an unordered list begins with a tag whose name is",
    "Name one texture a potter can create before firing the clay:",
    "If the tide goes out, the water level near the pier will",
    "What is the first letter of the English word kettle? Give just the letter",
    "In Python an empty dictionary can be written using the two characters",
    "A photographer walks into a dimly lit concert hall. Describe her first decision.",
    "A dozen eggs minus four broken eggs leaves a total of",
    "Which instrument do doctors use to listen to a heartbeat? It is called a",
    "Complete this Spanish sentence naturally: El domingo voy a visitar a mi",
    "A row in a CSV document separates its fields with a",
    "The plane landed on time, but the passengers stayed seated until the",
    "In a calendar, the month immediately following September is",
    "Write a one-line weather forecast for a windy harbor on a cold morning.",
    "An ASCII digit lies between zero and which final decimal digit? Answer:",
    "A developer wants a stack with last-in first-out behavior. To remove its top in Python, use",
    "Finish the simile in a single phrase: The snow on the bridge was as smooth as",
    "The capital of Kenya is the city of",
    "A runner travels eight kilometers in forty minutes. Her time per kilometer is",
    "Translate the color word 'blue' into Italian. The Italian adjective is",
    "A librarian places a sign on the return box. Write what the sign says.",
    "Water in an open kettle at sea level boils at roughly how many degrees Celsius?",
    "To combine two lists element by element in Python, the built-in function is",
    "After trying every key on the ring, he finally heard the lock",
    "Name the polygon with exactly six sides. The conventional name is",
    "Finish the German greeting: Guten Morgen, wie geht es",
    "A pair of socks and three more pairs contain how many individual socks in all?",
    "The most striking detail in the charcoal portrait was the artist's use of",
]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert len(set(PROMPTS)) == 56 and not set(PROMPTS).intersection(original.PROMPTS)
    original.PROMPTS = PROMPTS
    original.capture(a.snapshot, a.output)
