# Integration grading showcase

This is a dependency-free static showcase for the completed integration grading study. It compares one validation example against archived Qwen3 and Phi base, v0.5, v0.6, and v0.7 outputs. It does not run a model or send data anywhere.

From the repository root:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open `http://localhost:8000/demo/`.

The example shows differences in correctness, localization, taxonomy, and feedback. This project supports instructor review; it is not an autonomous grader.
