import asyncio
import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import ToolMessage
from dotenv import load_dotenv
load_dotenv()

SERVERS = {
    "demo server": {
        "transport": "stdio",
        "command": r"C:\Users\abhay.a012\OneDrive - Pine Labs Limited\parent\tempcodes\server\.venv\Scripts\python.exe",
        "args": [
            r"C:\Users\abhay.a012\OneDrive - Pine Labs Limited\parent\tempcodes\server\server.py"
        ]
    },
    "physics solver": {
        "transport": "stdio",
        "command": r"C:\Users\abhay.a012\OneDrive - Pine Labs Limited\parent\tempcodes\.venv\Scripts\python.exe",
        "args": [
            r"C:\Users\abhay.a012\OneDrive - Pine Labs Limited\parent\tempcodes\retrieve.py"
        ]
    },
    "expense": {
        "transport":"streamable_http",
        "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
    }
# if this fails, try "sse'
}

async def main():
    print('main function')
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()

    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool
        print(tool.name)

    print(tools)
    async with httpx.AsyncClient(verify=False) as async_client:
        llm = AzureChatOpenAI(
            azure_deployment="gpt-4o",
            api_version="2024-12-01-preview",
            azure_endpoint="https://pinelabs-ai-ml-uat-openai.cognitiveservices.azure.com/",
            http_async_client=async_client
        )

        llm_tooled = llm.bind_tools(tools)
        prompt = input("enter your query : ")
        final_prompt = prompt + "for the above given query find the best suitable tool binded to llm call, if there are insufficient arguements available for the tool then use some standard values so that no error can be formed- fill all the necessary values"
        response = await llm_tooled.ainvoke(final_prompt)
        print(response)
        selected_tool = response.tool_calls[0]["name"]
        selected_args = response.tool_calls[0]["args"]

        tool_result = await named_tools[selected_tool].ainvoke(selected_args)
        print(selected_tool)
        print(selected_args)
        print(tool_result[0]['text'])

        tool_message = ToolMessage(
            content=tool_result[0]["text"],
            tool_call_id=response.tool_calls[0]["id"]
        )

        final_response = await llm_tooled.ainvoke([prompt, response, tool_message])
        print(f"final response : {final_response.content}")

if __name__ == "__main__":
    asyncio.run(main())