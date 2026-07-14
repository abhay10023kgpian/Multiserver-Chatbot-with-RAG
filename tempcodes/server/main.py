from fastapi import FastAPI
from pydantic import BaseModel
from tools import TOOLS

app = FastAPI()
class MCPRequest(BaseModel):
    tools: str
    arguments: dict
    
@app.get("/tools")
def list_tools():
    return {"tools": list(TOOLS.keys())}

@app.post("/execute")
def execute_tools(request : MCPRequest):
    tool_name = request.tools
    if request.tools not in TOOLS:
        return {
            "status": "error",
            "message": f"tool - {request.tools} is not in server"
        }
    
    tool_function = TOOLS[tool_name]
    result = tool_function(**request.arguments)
    return {
        "status": "success",
        "tool": tool_name,
        "result":result
    }