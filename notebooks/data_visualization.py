import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from foraging.data import exclude, load_data

    return load_data, exclude, mo


@app.cell
def _(load_data, exclude, mo):
    data_dir = mo.notebook_dir().parent / "data" / "experiments" / "angelaki"
    pushes, issues = load_data(data_dir)
    pushes, exclusions = exclude(pushes)
    return issues, pushes, exclusions


@app.cell
def _(pushes):
    pushes


@app.cell
def _(issues):
    issues

@app.cell
def _(exclusions):
    exclusions

if __name__ == "__main__":
    app.run()
