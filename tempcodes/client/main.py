import requests
URL = "http://127.0.0.1:8000"
def method_post(tool_name, arguments):
    body = {
        "tools" : tool_name,
        "arguments": arguments
    }

    res = requests.post(f"{URL}/execute", json=body)
    return res.json()

def method_get():
    res = requests.get("http://127.0.0.1:8000/tools")
    return res.json()

def main():
    a = int(input("enter a : "))
    b = int(input("enter b : "))

    print(method_get())
    print(method_post(
        "calculator",
        {
            "a":a,
            "b":b
        }
    ))

if __name__ == "__main__":
    main()
