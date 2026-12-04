Passer au contenu principal
Conditions d’achèvement
In groups of three, choose one project from the list and implement the solution for the defined problem. You can use AI for coding.

Each project should be presented on the defense day by each group memmber and a separate report should be submitted.

The presentation lasts 10 minutes and should descibe the problem, the metholodgy used to solve th e task, the dataset and the metric used for the evalution, as well as the discussion of the results.

The report should be produced following the guidelines for the short ACL papers (https://github.com/acl-org/acl-style-files) and should contain:

Abstract: short description of the problem and main findings
Introduction: description of the problem, why it is important, short description of the method that you used to solve it, and main findings. Also include the repartition of the tasks in the group (including AI assistant).
Related work: description of the papers that are related to your work (e.g., ways to create SQL queries from graphs or paper introducing the LoRA method).
Methodology: to which task is your problem translated and what method did you use to approach this task?
Dataset: description of the dataset that you used for your task
Evaluation: descirition of the metric that you used to evaluate the success of your model and what you perceive as success. you can use either quantitative metrics or qualitative ones (even custom ones if you do human evaluation).
Results and discussion: descipriton of the performance of your algorithm on the given dataset with the given metric, discussion of the failure cases, error analysis. Should include at least one table or figue.
Conclusion: main findings of your project, limitations of your solution and what else can be done in the future to solve this problem better.
Bibliography: list of resources (e.g., papers, dataset links, AI assistants) that you used to work on this project
Appendix: unlimited pages to describe resources used to train the model (time, gpu, cpu, memory load), additional discussions, plots, and other things that are relevant for your study but did not fit in the main part of the paper.
Use the Overleaf template from the provided link for simplicity.

This is an example of a well-written short paper which you can use as a reference: https://aclanthology.org/2025.acl-short.94/

In addition to the report, submit the code for the experiments (as python scripts or a jupyter notebook).

For each project, use LoRA or QLoRA for fine-tuning. For each provided dataaset start with a sample of 200-500 training examples then expand if your local our colab resourses allow for it.

In groups of three, choose one project from the list and implement a solution to the defined problem. You can use AI for coding.

The main goal of the project is to compare the original model before fine-tuning with the two approaches listed for your chosen project, using the same evaluation examples.

Each project should be presented on the defence day, with every group member participating, and a separate report should be submitted. Submit one report per group.

The presentation lasts 10 minutes and should describe the problem, the methodology used to solve the task, the dataset and evaluation metrics, and the results.

The report should follow the guidelines for ACL short papers and contain the sections below. The main report is limited to four pages, excluding references and appendices.

Abstract: A short description of the problem and main findings.
Introduction: A description of the problem, why it is important, a short description of your method, and the main findings. Also include the division of tasks within the group and explain how AI assistants were used.
Related work: A description of papers related to your work, such as papers on generating SQL queries from natural language or the paper introducing LoRA.
Methodology: How is your problem formulated as a task, and what method did you use to approach it?
Dataset: A description of the dataset used for your task. Use separate training, validation and test sets, and do not use test data for training or model selection.
Evaluation: A description of the metrics used to evaluate your model and what you consider a successful result. You can use quantitative or qualitative measures, including custom criteria for human evaluation. Include at least one quantitative measure and, if you use human evaluation, describe the criteria, number of examples and evaluators.
Results and discussion: A description of your model’s performance on the dataset, measured using your chosen metrics, along with a discussion of failure cases and error analysis. Include at least one table or figure.
Conclusion: The main findings of your project, the limitations of your solution as well as possible ethical considerations, and possible directions for future work.
Bibliography: A list of resources used for the project, such as papers, datasets and AI assistants.
Appendix: Unlimited additional pages describing the resources used to train the model—training time, GPU and CPU specifications, and memory usage as well as additional discussions, plots and other relevant material that did not fit in the main paper.
For simplicity, use the official Overleaf template.

This is an example of a well-written short paper that you can use as a reference: WiCkeD: A Simple Method to Make Multiple Choice Benchmarks More Challenging.

In addition to the report, submit the code for your experiments as Python scripts or a Jupyter notebook. Include the model checkpoint name, training settings, random seed and instructions for running your code.

For each project, use LoRA or QLoRA for fine-tuning and Qwen/Qwen2.5-0.5B. Start with a sample of 200–500 training examples, then expand it if your local machine or Colab resources allow. You can also switch to a bigger model (1.5B params), if resources allow.


4. Strict JSON tool-call generation

Fine-tune a model to turn user requests into valid JSON tool calls, without adding explanations or Markdown formatting.

Compare: Training on tool-call generation alone versus training on both generation and repair of incorrectly formatted calls.
Input: A user request and tool definitions. Repair examples also include an incorrectly formatted call.
Output: A JSON array containing the required function names and arguments.
Dataset: Salesforce xLAM Function Calling 60k. Create train/validation/test sets.