from fastmcp import FastMCP
from pydantic import BaseModel
from tools import TOOLS

mcp = FastMCP("demo server")

    
@mcp.tool()
def calculator(a : int, b: int)->int:
    return a + b

if __name__ == "__main__":
    mcp.run()