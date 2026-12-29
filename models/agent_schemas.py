from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field 
from typing import List, Optional, Literal


class WebberAgent_Schema(BaseModel):

    messages: List[AnyMessage]


class DataLakeDevAgent_Schema(BaseModel):
    messages : list[AnyMessage]

class AnalystAgent_Schema(BaseModel):
    messages : list[AnyMessage]


class MainAgent_Schema(BaseModel):
    messages: list[AnyMessage]
    route: Literal["datalake", "analyst", "web","pseudo"]

    