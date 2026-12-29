# FedEx Data Lake Agent

An end-to-end, multi-agent data lake assistant built with **Python, LangChain, LangGraph, Amazon S3, and Tavily**.

<img src = "C:\Users\ESWAR\Downloads\Architecture (2).png" alt="Architecture Diagram" width="600">

## Features

### Main routing agent

- Accepts a natural-language request.
- Uses an LLM to classify the request as `datalake`, `analyst`, or `web`.
- Invokes only the relevant sub-agent.
- Preserves the LangGraph message state and returns the sub-agent result.

### Data Lake Developer Agent

The AWS S3 sub-agent can:

- Create and list buckets
- Upload and download files
- Copy or move objects
- Permanently delete files
- Create logical folders using S3 object prefixes
- List files recursively or within a prefix
- Check whether an object exists
- Retrieve S3 object metadata
- Protect existing destinations unless `overwrite=True`

Object keys are normalized to prevent path traversal and accidental use of empty or parent-directory paths.

### Insights Analyst Agent

The analyst sub-agent can execute Python code to:

- Read CSV files from the `uploads/` directory
- Analyze data with Pandas
- Calculate totals, averages, counts, and distributions
- Filter, sort, and group records
- Generate printed analysis or computed expressions

### Webber Agent

The web sub-agent uses the Tavily Search API to fetch current search results for questions such as recent news, market updates, or public facts.
