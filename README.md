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

The script can then be executed directly within the gem5 environment. You can modify the system configurations in runner.py to adapt the CoTM to different system configurations.

CoTM uses CCTA (https://github.com/ntuliuteam/CCTA) to extract cache-coherence metrics during runtime, which are then incorporated into the task mapping process. Please ensure that CCTA is installed and properly configured before running CoTM.


#Results
-------------------------------------------------------------------------------------------------------------

Please refer to the paper.



#Project Information
-------------------------------------------------------------------------------------------------------------

Copyright (c) HP-NTU Digital Manufacturing Corporate Lab, Nanyang Technological University, Singapore.

If you find our model helps your research, please consider citing it: 

```bib
@misc{xiong2026mappinggraphslearningcoherence,
      title={Mapping Without Graphs: Learning Coherence Traffic for Task Placement}, 
      author={Guochu Xiong and Tianrui Ma and Weichen Liu},
      year={2026},
      eprint={2607.18879},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2607.18879}, 
}
```
Contributors: Guochu Xiong, Tianrui Ma and Weichen Liu.

If you have any comments, questions, or suggestions please create an issue on github or contact us via email.

Guochu Xiong<guochu001 [AT] e [DOT] ntu [DOT] edu [DOT] sg>
