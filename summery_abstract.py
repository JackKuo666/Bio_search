import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env 文件
load_dotenv()
api_key = os.getenv('OPENAI_API_KEY')
base_url = os.getenv("OPENAI_BASE_URL")

client_openai = OpenAI(
    api_key=api_key,
    base_url=base_url,
)


def summarize_abstract(abstract, instructions="Summarizes the provided abstract"):
    """
    Summarizes the provided abstract using a specified LLM model.

    Parameters:
    - abstract (str): The abstract text to be summarized.

    Returns:
    - str: A summary of the abstract, condensed into one to two sentences.
    """
    print("use openai api: gpt-4o-mini")
    client = client_openai
    formatted_text = "\n".join(f"{idx + 1}. {abstract}" for idx, abstract in enumerate(abstracts))
    try:
        # Create a chat completion with the abstract and specified LLM model
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": f'"{formatted_text}" {instructions}'}],
            model="gpt-4o-mini",
        )
    except Exception as e:  # Catch the exception
        print(f"An error occurred: {e}")  # Print the error
        return 'LLM API not available or above the usage limit.'

    # Return the summarized content
    return chat_completion.choices[0].message.content


if __name__ == "__main__":
    # Example usage
    abstracts = [
        "This is the first abstract.",
    ]
    LLM_prompt = "Review the abstracts listed above and create a list and summary that captures their main themes and findings. Identify any commonalities across the abstracts and highlight these in your summary. Ensure your response is concise, avoids external links, and is formatted in markdown.\n\n"

    print(summarize_abstract(abstracts, instructions=LLM_prompt))
