# CoTM （Coherence-Aware Task Mapping）

A coherence-aware task mapping framework that infers inter-task dependencies from runtime cache coherence behavior and system-level performance metrics. It leverages the inferred dependencies to guide task placement through a combination of dependency-aware modeling, greedy mapping, and multi-start optimization, iteratively refining task-to-core assignments to reduce coherence overhead and NoC communication costs.

<div align="center">
  <img src="docs/new_mapping_workflow_2.jpg" alt="workflow" width="600"/>
</div>

#How to use it
-------------------------------------------------------------------------------------------------------------

CoTM is implemented and executed within the gem5 environment. Therefore, the entire task_mapping directory must be placed under gem5/configs/ before execution.

To run CoTM, navigate to the graph_build directory and execute:

python task_mapping.py

The script can be executed directly within the gem5 environment. You can modify runner.py to specify the target system and workloads for CoCo.

CoTM uses CCTA (https://github.com/ntuliuteam/CCTA) to extract cache-coherence metrics during runtime, which are then incorporated into the task mapping process. Please ensure that CCTA is installed and properly configured before running CoTM.


#Results
-------------------------------------------------------------------------------------------------------------

Please refer to the paper.



#Project Information
-------------------------------------------------------------------------------------------------------------

Copyright (c) HP-NTU Digital Manufacturing Corporate Lab, Nanyang Technological University, Singapore.

If you find our model helps your research, please consider citing it: 

Guochu Xiong, Tianrui Ma, and Weichen Liu. 2026. Mapping Without Graphs: Learning Coherence Traffic for Task Placement.
In IEEE/ACM International Conference on Computer-Aided Design (ICCAD '26), November 08–12, 2026, San Jose, CA, USA. ACM, New York, NY, USA, 9 pages. https://doi.org/10.1145/3831252.3834103

Contributors: Guochu Xiong, Tianrui Ma and Weichen Liu.

If you have any comments, questions, or suggestions please create an issue on github or contact us via email.

Guochu Xiong<guochu001 [AT] e [DOT] ntu [DOT] edu [DOT] sg>
