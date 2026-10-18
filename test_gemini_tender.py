import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents="""
Answer using only the following tender information.

Tender information:
EMD Amount: 1975320

Question:
What is the EMD amount?

If the information is not provided, say:
The information is not available in the retrieved tender documents.
"""
    )

    print("\nSUCCESS: Gemini API is working!")
    print("\nQuestion: What is the EMD amount?")
    print("\nAnswer:")
    print(response.text)

except Exception as e:
    print("\nGemini API test failed:")
    print(e)

finally:
    client.close()