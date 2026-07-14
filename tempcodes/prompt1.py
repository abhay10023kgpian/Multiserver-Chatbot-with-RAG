import json
import os
from langchain_core.prompts import PromptTemplate
prompt1 = PromptTemplate(
    template="return json output,for the given {chathistory} you have only to analyze the userinput and classify and combine the difficulty and creativity level with a strict json response in values between 0 to 1. instruction : 0 to 0.3 for low difficulty and low creativity, 0.3 to 0.7 for medium difficulty and medium creativity, 0.7 to 1 for  high difficulty and high creativity all for the users demand of type of answer required" \
    "json formant is topic: extract topic name from user_input, confidence : the combined integer score ",

    input_variables=["chathistory"]
)

save_dir = r"C:\Users\abhay.a012\OneDrive - Pine Labs Limited\parent\tempcodes"
os.makedirs(save_dir, exist_ok=True)
file_path = os.path.join(save_dir, "template.json")
prompt1.save(file_path)