print('working1')

from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage,AIMessage, SystemMessage
import os
from pydantic import BaseModel

from dotenv import load_dotenv

load_dotenv()

class Output(BaseModel):
    topic: str
    confidence: float
    
AZURE_DEPLOYMENT_NAME = os.getenv("AZURE_GPT4O_DEPLOYMENT_NAME", "gpt-4o")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    
model = AzureChatOpenAI(
    azure_deployment=AZURE_DEPLOYMENT_NAME,
    api_version=API_VERSION,
    azure_endpoint=os.getenv("AZURE_ENDPOINT")
)
model2 = AzureChatOpenAI(
    azure_deployment=AZURE_DEPLOYMENT_NAME,
    api_version=API_VERSION,
    azure_endpoint=os.getenv("AZURE_ENDPOINT")
).with_structured_output(Output)
chathistory = [
    SystemMessage("you are a science teacher assisstant of a class 10th physics subject")
]
user_input = input('tell us what you are heading to:')
chathistory.append(HumanMessage(user_input))

prompt = PromptTemplate(
    template="return json output,for the given {chathistory} you have only to analyze the userinput and classify and combine the difficulty and creativity level with a strict json response in values between 0 to 1. instruction : 0 to 0.3 for low difficulty and low creativity, 0.3 to 0.7 for medium difficulty and medium creativity, 0.7 to 1 for  high difficulty and high creativity all for the users demand of type of answer required" \
    "json formant is topic: extract topic name from user_input, confidence : the combined integer score ",

    input_variables=["chathistory"]
)

prompt1 = prompt.invoke(chathistory)

result1 = model2.invoke(prompt1)
print(result1)
topic = result1.topic
confidence = result1.confidence

prompt2 = PromptTemplate(
    template="""You are a Grade 10 Physics teacher.

Analyze the chat history and {topic}.

If the difficulty-creativity score is between 0 and 0.3, respond in BASIC TEACHING MODE.

Rules:
- Use very simple language
- Be polite and encouraging
- Explain the concept step by step in an easy way
- Avoid advanced terminology unless explained
- Give a short summary at the end

Finally include:
1. Flashcards (3 to 5)
2. Easy-to-remember key points (bullet format)

Output must be clear and student-friendly.""",
    input_variables=[topic]
)

prompt3 = PromptTemplate(
    template="""You are a Grade 10 Physics teacher.

Analyze the chat history and topic as {topic}.

If the difficulty-creativity score is between 0.3 and 0.7, respond in PRACTICE AND TEST MODE.

Rules:
- Give a brief explanation (not too detailed)
- Focus on understanding and application
- Maintain a teaching tone

Then include:
1. One conceptual/theory question for testing understanding
2. One numerical problem based on the same topic
3. Encourage the student to attempt before checking answers

Keep difficulty moderate and aligned with Grade 10 level.""",
    input_variables=[topic]
)

prompt4 = PromptTemplate(
    template="""You are a Grade 10 Physics teacher.

Analyze the chat history and user input as {topic}.

If the difficulty-creativity score is between 0.7 and 1, respond in ADVANCED CHALLENGE MODE.

Rules:
- Assume strong conceptual understanding
- Do NOT give basic explanation unless necessary
- Focus on deep thinking and application

Then include:
1. One advanced theory question that tests conceptual depth
2. One hard numerical problem requiring multi-step reasoning

Make the questions challenging but still within Grade 10 syllabus boundaries.
Encourage critical thinking.""",
    input_variables=[topic]
)


if confidence <= 0.3:
    result = model.invoke(prompt2.invoke(result1))
elif confidence <= 0.7:
    result = model.invoke(prompt3.invoke(result1))
else :
    result = model.invoke(prompt4.invoke(result1))


print(result.content)
