"""Usage: python make_call_plivo.py [number]   (or set MY_NUMBER in .env)"""
import os
import re
import sys

import plivo
from dotenv import load_dotenv

load_dotenv()

to_number = sys.argv[1] if len(sys.argv) > 1 else os.environ["MY_NUMBER"]
host = os.environ["PUBLIC_HOST"].replace("https://", "").replace("http://", "").strip("/")
contact = re.sub(r"\D", "", to_number)  # digits only: used to look the person up in contacts.json

client = plivo.RestClient(os.environ["PLIVO_AUTH_ID"], os.environ["PLIVO_AUTH_TOKEN"])
response = client.calls.create(
    from_=os.environ["PLIVO_FROM_NUMBER"],
    to_=to_number,
    answer_url=f"https://{host}/answer?contact={contact}",  # Plivo fetches instructions here
    answer_method="POST",
)
print(f"Calling {to_number} ...")
print(response)