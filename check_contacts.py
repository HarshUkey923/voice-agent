"""See exactly what the agent will read back for a number, without making a call.

Usage:  python check_contacts.py 919923232979
"""
import os
import sys

from plivo_agent import contacts_path, load_known

number = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MY_NUMBER", "")
print("Looking in:", contacts_path())
print("Number    :", number)
print()
known = load_known(number)
print()
if known:
    print("The agent will read these back first:")
    for field, value in known.items():
        print(f"  {field}: {value}")
else:
    print("Nothing usable on file, so the agent will ask every question from scratch.")