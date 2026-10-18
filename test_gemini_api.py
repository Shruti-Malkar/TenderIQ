import os
import time
import random
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

client = genai.Client(api_key=api_key)

try:
    for attempt in range(3):
        try:
            print(f"Attempt {attempt + 1}/3...")

            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=(
                    "Explain Earnest Money Deposit (EMD) "
                    "in a government tender in simple words."
                )
            )

            print("\nSUCCESS: Gemini API is working!")
            print(response.text)
            break

        except Exception as e:
            error = str(e)
            print(f"Request failed: {error}")

            if "503" not in error or attempt == 2:
                print("\nGemini API test unsuccessful.")
                break

            wait_seconds = (2 ** attempt) + random.uniform(0, 1)
            print(f"Retrying in {wait_seconds:.1f} seconds...")
            time.sleep(wait_seconds)

finally:
    client.close()