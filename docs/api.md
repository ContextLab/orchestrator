# Python API

```python
from orchestrator import load_pipeline, run, validate

pipeline = load_pipeline("pipeline.yaml")
validate(pipeline)                       # raises PipelineError listing every problem
result = run(pipeline, {"topic": "bees"}, models={"default": "lmstudio:qwen/qwen4-35b-a3b"})
print(result.outputs, result.run_dir, result.usage, result.warnings)
```

`arun` is the async version of `run`, for use inside an event loop.

## Running

```{eval-rst}
.. autofunction:: orchestrator.run
.. autofunction:: orchestrator.arun
.. autoclass:: orchestrator.RunResult
   :members:
.. autoexception:: orchestrator.RunFailed
```

## Loading and validating

```{eval-rst}
.. autofunction:: orchestrator.load_pipeline
.. autofunction:: orchestrator.parse_pipeline
.. autofunction:: orchestrator.load_yaml_text
.. autofunction:: orchestrator.validate
.. autofunction:: orchestrator.problems
.. autoexception:: orchestrator.PipelineError
```
