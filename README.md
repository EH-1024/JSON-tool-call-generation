# JSON-tool-call-generation

Strict JSON tool-call generation

Fine-tune a model to turn user requests into valid JSON tool calls, without adding explanations or Markdown formatting.

Compare: Training on tool-call generation alone versus training on both generation and repair of incorrectly formatted calls.
Input: A user request and tool definitions. Repair examples also include an incorrectly formatted call.
Output: A JSON array containing the required function names and arguments.
Dataset: Salesforce xLAM Function Calling 60k. Create train/validation/test sets.
