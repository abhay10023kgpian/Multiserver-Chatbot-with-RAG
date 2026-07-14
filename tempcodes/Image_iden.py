import argparse
import sys
import base64
import os
import httpx
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv()

def main(image_path: str):
    """
    Extracts text from a banking form image using Azure OpenAI.
    """
    load_dotenv()

    # ---------- CONFIG ----------
    # Using environment variables for configuration is a good practice.
    azure_deployment_name = os.getenv("AZURE_GPT4O_DEPLOYMENT_NAME", "gpt-4o")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    azure_endpoint = os.getenv("AZURE_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")

    if not all([azure_endpoint, api_key, azure_deployment_name, api_version]):
        print(
            "Error: AZURE_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_GPT4O_DEPLOYMENT_NAME, "
            "and AZURE_OPENAI_API_VERSION must be set in your environment.",
            file=sys.stderr,
        )
        sys.exit(1)

    # It's strongly recommended to remove `http_client=httpx.Client(verify=False)`.
    # Disabling SSL verification is a security risk.
    # If you have certificate issues, configure your system's trust store
    # or use the SSL_CERT_FILE environment variable.
    llm = AzureChatOpenAI(
        azure_deployment=azure_deployment_name,
        azure_endpoint=azure_endpoint,
        api_key=api_key,
        api_version=api_version,
        # http_client=httpx.Client(verify=False) # <-- Security risk
    )

    # ---------- IMAGE ----------
    try:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
    except FileNotFoundError:
        print(f"Error: Image file not found at '{image_path}'", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading image file: {e}", file=sys.stderr)
        sys.exit(1)

    # ---------- PROMPT ----------
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": """
Extract all visible text from this banking form.

Return:
- name
- bank name
- account number
- IFSC
- date
- checked checkboxes
- amount
- signatures present or not

Return strict JSON only.
""",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_data}"},
            },
        ]
    )

    # ---------- INVOKE ----------
    try:
        response = llm.invoke([message])
        print(response.content)
    except Exception as e:
        print(f"An error occurred during the API call: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from a banking form image.")
    parser.add_argument("image_path", help="The path to the image file.")
    args = parser.parse_args()
    main(args.image_path)