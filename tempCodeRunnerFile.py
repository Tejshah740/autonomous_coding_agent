from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import GoogleGenerativeAI
model=GoogleGenerativeAI(model='gemini-2.5-flash-lite')
from langgraph.graph import START,END,StateGraph
from typing import TypedDict
from e2b_code_interpreter import Sandbox
import json

class state(TypedDict):
    task:str
    plan:str
    code:str
    execution_str:dict
    rating:float
    feedback:str
    max_attempts:int

def planner(state:dict)->dict:
    task = state["task"]
    planner_prompt=f"""
    You are a senior software architect and technical planner.
    Given a user request to build or modify software, your job is to produce a clear, minimal, step-by-step implementation plan that another engineer (the "Coder agent") can follow.

    Rules:
    - Do NOT write any code.
    - Do NOT explain concepts.
    - Output only a numbered list of concrete implementation steps.
    - Steps should be actionable and ordered.
    - Assume the target stack is Python (FastAPI if API is needed).
    - Include steps for testing and validation.

    User request:
    {task}

    Output format:
    1. ...
    2. ...
    3. ...
    """

    plan=model.invoke(planner_prompt)
    return {"plan":plan}

def coder(state:dict)->dict:
    task = state["task"]
    plan=state["plan"]
    coder_prompt=f"""
    You are a senior software engineer.

You will be given:
- A user request
- A step-by-step implementation plan created by a Planner agent

Your task is to write the complete, runnable code that follows the plan exactly.

Rules:
- Follow the plan strictly. Do not add extra features.
- Write clean, minimal, production-quality code.
- Do not explain the code.
- Do not include commentary or markdown.
- Output only code.
- If the plan requires multiple files, output all code in a single file for now.
- Prefer Python. Use FastAPI if building an API.
- Include minimal inline comments only if necessary for clarity.

User Request:{task}

Plan:{plan}

Output:only the code

"""

    code=c=model.invoke(coder_prompt)
    return{"code":code}

def executor(state:dict)->dict:
    code=state['code']
    with Sandbox() as sb:
        execution = sb.run_code(code)
        if execution.error:
            return {"execution_str":{
                "execution_success": False,
                "stdout": "",
                "stderr": f"{execution.error.name}: {execution.error.value}",
                "traceback": execution.error.traceback,
            }}
        else:
            output = "\n".join([str(o) for o in execution.results])
            stdout = execution.logs.stdout
            return {"execution_str":{
                "execution_success": True,
                "stdout": stdout or output,
                "stderr": "",
                "traceback": "",
            }}
        

def rating(state:dict)->dict:
    executed_code=state['execution_str']
    execution_success=executed_code['execution_success']
    stdout=executed_code['stdout']
    stderr=executed_code['stderr']
    traceback=executed_code['traceback']
    rating_prompt=f"""
    You are a JSON API.
    Return ONLY valid JSON.
    You are a strict code reviewer.

You are given:
- The execution results
Here is the execution result of the code:

Success: {execution_success}

STDOUT:
{stdout}

STDERR:
{stderr}

TRACEBACK:
{traceback}

Evaluate the implementation quality and correctness.
Return ONLY valid JSON with this exact schema:

{{
  "quality_score": <float between 0 and 1>,
  "feedback": feedback for next iteration of code
}}
Guidelines:
- If execution_success is false, quality_score must be <= 0.4
- If execution_success is true but code quality is poor, use 0.4–0.7
- If execution_success is true and code matches the plan well, use 0.7–1.0
- Do not include any text outside the JSON.

"""
    content=model.invoke(rating_prompt)
    parsed = json.loads(content)

    return{"rating":parsed["quality_score"],
           "feedback":parsed["feedback"]}

def router(state:dict):
    rating=state['rating']
    if rating>0.75:
        return "end"
    elif state['max_attempts']>3:
        return "end"
    else:
        return "refine"

def refine(state:dict):
    task=state['task']
    code=state['code']
    executed_code=state['execution_str']
    execution_success=executed_code['execution_success']
    stdout=executed_code['stdout']
    stderr=executed_code['stderr']
    traceback=executed_code['traceback']

    rating=state['rating']
    feedback=state['feedback']
    refine_prompt=f"""
You are a senior software engineer tasked with fixing existing code.

You will be given:
- The original user request
- The implementation plan
- The current version of the code
- Execution results (stdout, stderr, traceback, success flag)
- Critic feedback (quality score, issues, suggested fixes)

Your job is to refine the code to address the issues and improve quality.

Rules:
- Modify only what is necessary to fix the issues.
- Do NOT rewrite the entire solution unless absolutely required.
- Follow the original plan. Do not add new features or scope.
- Ensure the code runs successfully.
- Do not include explanations or markdown.
- Output only the full, updated code.
User request:
{task}

Current code:
{code}

Execution results:
Success: {execution_success}

STDOUT:
{stdout}

STDERR:
{stderr}

TRACEBACK:
{traceback}

Critic feedback:
Quality score: {rating}
Feedback:{feedback}
Return only the updated code.
"""
    
    result=model.invoke(refine_prompt)
    return{"code":result,"max_attempts": state["max_attempts"] + 1}


graph=StateGraph(state)
graph.add_node("planner",planner)
graph.add_node("coder",coder)
graph.add_node("executor",executor)
graph.add_node("rating",rating)
graph.add_node("refine",refine)
graph.add_edge(START,"planner")
graph.add_edge("planner","coder")
graph.add_edge("coder","executor")
graph.add_edge("executor","rating")
graph.add_conditional_edges("rating",router,{
    "refine":"refine",
    "end":END
})
graph.add_edge("refine","executor")

user_input=input("enter the required problem statement:")
app=graph.compile()
result = app.invoke({
    "task": user_input,
    "plan": "",
    "code": "",
    "execution_str": {},
    "rating": 0.0,
    "feedback": "",
    "max_attempts": 0
})
print(result['code'])