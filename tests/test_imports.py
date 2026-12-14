"""Smoke tests to verify all modules can be imported."""


def test_import_data():
    """Test that the data module can be imported."""
    from auxiliary import data

    assert hasattr(data, "build_scm_data")


def test_import_scm():
    """Test that the synthetic control module can be imported."""
    from auxiliary import scm

    assert hasattr(scm, "solve_w")


def test_import_results():
    """Test that the results module can be imported."""
    from auxiliary import results

    assert hasattr(results, "main_result")


def test_import_plots():
    """Test that the plots module can be imported."""
    from auxiliary import plots

    assert hasattr(plots, "figure2")


def test_import_dags():
    """Test that the DAG module can be imported."""
    from auxiliary import dags

    assert hasattr(dags, "plot_dag_scm")
