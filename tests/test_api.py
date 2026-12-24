import numpy as np
import pandas as pd
import pytest
import sklearn.metrics

import audmetric


@pytest.mark.parametrize(
    "truth,prediction,labels,to_string",
    [
        (
            np.random.randint(0, 10, size=5),
            np.random.randint(0, 10, size=5),
            None,
            False,
        ),
        (
            pd.Series(np.random.randint(0, 10, size=5)).astype("Int64"),
            pd.Series(np.random.randint(0, 10, size=5)).astype("Int64"),
            None,
            False,
        ),
        (
            np.random.randint(0, 10, size=1),
            np.random.randint(0, 10, size=1),
            list(range(1, 10)),
            False,
        ),
        (
            np.random.randint(0, 10, size=10),
            np.random.randint(0, 10, size=10),
            list(range(1, 10)),
            False,
        ),
        (
            np.random.randint(0, 10, size=10),
            np.random.randint(0, 10, size=10),
            None,
            True,
        ),
        (
            np.array([]),
            np.array([]),
            None,
            False,
        ),
        (
            np.array([0]),
            np.array([0]),
            [1],
            False,
        ),
        (
            np.zeros(10),
            np.zeros(10),
            None,
            False,
        ),
        (
            np.arange(10),
            np.arange(10),
            list(range(1, 10)),
            False,
        ),
        (
            np.arange(10),
            np.arange(1, 11),
            list(range(1, 10)),
            False,
        ),
        (np.arange(5), np.array([1, 2, 3, 4, 6]), list(range(5)), False),
    ],
)
def test_accuracy(truth, prediction, labels, to_string):
    if to_string:
        truth = [str(w) for w in truth]
        prediction = [str(w) for w in prediction]

    if labels:
        mask = np.nonzero(
            np.logical_and(np.isin(truth, labels), np.isin(prediction, labels))
        )
        truth = truth[mask]
        prediction = prediction[mask]
    if len(prediction) == 0:
        accuracy = np.nan
    else:
        accuracy = sklearn.metrics.accuracy_score(
            list(truth),
            list(prediction),
        )

    np.testing.assert_almost_equal(
        audmetric.accuracy(truth, prediction, labels=labels),
        accuracy,
    )


@pytest.mark.parametrize(
    "truth, prediction, expected_fmr, expected_fnmr, expected_thresholds",
    [
        (
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ),
        (
            [True, True, False, False],
            [True, True, False, False],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ),
        (
            [True, True, False, False],
            [1, 1, 0, 0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ),
        (  # similarities > 1 or < 0
            [True, True, False, False],
            [1.5, 1.5, -1.0, -1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [-1.0, 1.5],
        ),
        (  # unordered
            [1, 0, 1, 1],
            [0.5, 0.4, 0.8, 0.2],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1 / 3, 1 / 3, 2 / 3],
            [0.2, 0.4, 0.5, 0.8],
        ),
        (  # mixed truth types
            [1, False, 1, True],
            [0.5, 0.4, 0.8, 0.2],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1 / 3, 1 / 3, 2 / 3],
            [0.2, 0.4, 0.5, 0.8],
        ),
        # Float values not allowed in truth
        pytest.param(
            [1, 0.5, 0, 0],
            [1, 1, 0, 0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_detection_error_tradeoff(
    truth, prediction, expected_fmr, expected_fnmr, expected_thresholds
):
    ret = audmetric.detection_error_tradeoff(truth, prediction)
    # Check return types
    assert len(ret) == 3  # fmr, fnmr, thresholds
    for arr in ret:
        assert type(arr) == np.ndarray  # noqa: E721
        for val in arr:
            assert isinstance(val, np.floating)
    # Check return values
    fmr, fnmr, thresholds = ret
    np.testing.assert_almost_equal(fmr, expected_fmr)
    np.testing.assert_almost_equal(fnmr, expected_fnmr)
    np.testing.assert_almost_equal(thresholds, expected_thresholds)


@pytest.mark.parametrize(
    "truth, prediction, expected_eer, expected_threshold",
    [
        (
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            0,
            1,
        ),
        (
            [True, True, False, False],
            [1, 1, 0, 0],
            0,
            1,
        ),
        (
            [True, True, False, False],
            [True, True, False, False],
            0,
            1,
        ),
        (
            [1, 1, 0, 0],
            [0.9, 0.9, 0.1, 0.1],
            0,
            0.9,
        ),
        (
            [1, 1, 0, 0],
            [1, 0.1, 0.1, 0],
            0.25,
            0.1,
        ),
        (
            [1, 1, 0, 0],
            [0.8, 0.7, 0.4, 0.1],
            0,
            0.7,
        ),
        (
            [1, 1, 0, 0, 0],
            [0.8, 0.7, 0.4, 0.1, 0.1],
            0,
            0.7,
        ),
        # Non integer truth not allowed
        pytest.param(
            [0.9, 0.9, 0.1, 0.1],
            [0.9, 0.9, 0.1, 0.1],
            0,
            1,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_equal_error_rate(truth, prediction, expected_eer, expected_threshold):
    r"""Test audmetric.equal_error_rate().

    The expected values for EER and the thresholds
    were calculated by the ``pyeer`` package,
    see https://github.com/manuelaguadomtz/pyeer.

    """
    eer, stats = audmetric.equal_error_rate(truth, prediction)
    # Check expected results
    assert isinstance(eer, float)
    assert isinstance(stats.threshold, float)
    assert eer == expected_eer
    assert stats.threshold == expected_threshold


def test_equal_error_rate_warnings():
    # No imposter scores (division by 0)
    truth = np.array([1, 1])
    prediction = np.array([1, 1])
    warning = "invalid value encountered"
    with pytest.warns(RuntimeWarning, match=warning):
        eer, stats = audmetric.equal_error_rate(truth, prediction)

    # Curves to not overlap
    truth = np.array([1, 1, 0])
    prediction = np.array([0.5, 0.5, 0.5])
    warning = (
        r"false match rate and false non-match rate curves "
        r"do not intersect each other"
    )
    with pytest.warns(RuntimeWarning, match=warning):
        eer, stats = audmetric.equal_error_rate(truth, prediction)


@pytest.mark.parametrize(
    "truth,prediction,eer",
    [
        ([], [], 0),
        ([[]], [[]], 0),
        ([[None]], [[]], 1.0),
        ([[None]], [[1]], 1.0),
        ([[None]], [[1, 2]], 1.0),
        ([[0], []], [[1], []], 0.5),
        ([[0, 1]], [[0]], 0.5),
        ([[0]], [[0, 1]], 0.5),
        ([[0, 1], [2]], [[0], [2]], 0.25),
        pytest.param(
            [[0, 1]], [[0], [2]], 0.0, marks=pytest.mark.xfail(raises=ValueError)
        ),
        ("lorem", "lorm", 0.2),
        (["lorem"], ["lorm"], 0.2),
        (["lorem", "ipsum"], ["lorm", "ipsum"], 0.1),
        pytest.param(
            ["lorem", "ipsum"],
            ["lorm"],
            0.0,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_event_error_rate(truth, prediction, eer):
    np.testing.assert_equal(audmetric.event_error_rate(truth, prediction), eer)


@pytest.mark.parametrize(
    "class_range,num_elements,to_string,percentage",
    [
        ([0, 10], 5, False, False),
        ([0, 10], 1, False, False),
        ([0, 10], 10, False, False),
        ([0, 2], 100, False, False),
        ([0, 10], 10, True, False),
        ([0, 10], 100, True, True),
        ([0, 10], 10, True, True),
    ],
)
def test_confusion_matrix(class_range, num_elements, to_string, percentage):
    t = np.random.randint(class_range[0], class_range[1], size=num_elements)
    p = np.random.randint(class_range[0], class_range[1], size=num_elements)

    if to_string:
        t = [str(w) for w in t]
        p = [str(w) for w in p]

    cm = audmetric.confusion_matrix(t, p, normalize=percentage)

    if percentage:
        cm_sklearn = sklearn.metrics.confusion_matrix(t, p, normalize="true")
    else:
        cm_sklearn = sklearn.metrics.confusion_matrix(t, p)

    np.testing.assert_almost_equal(cm, cm_sklearn)


@pytest.mark.parametrize(
    "truth,prediction,edit_distance",
    [
        ("lorem", "lorem", 0),
        ("lorem", "", 5),
        ("", "lorem", 5),
        ("lorem", "lorm", 1),
        ("lorem", "lorrem", 1),
        ("lorem", "lorom", 1),
        ("lorem", "morel", 2),
        ([], [0], 1),
        ([0], [], 1),
        ([0, 1, 2], [0, 1], 1),
        ([0, 1, 2], [0, 1, 1], 1),
        ([None], [], 1),
        ([None], [1], 1),
        ([None], [1, 2], 2),
        (np.array([1, 2]), np.array([1, 3]), 1),
        (np.array([1, 2]), np.array([1, 2]), 0),
        (np.array([1, 2]), np.array([1, 2, 3]), 1),
        (np.array([], dtype=int), np.array([1, 2]), 2),
        ([1, 2], np.array([2, 2]), 1),
    ],
)
def test_edit_distance(truth, prediction, edit_distance):
    np.testing.assert_equal(audmetric.edit_distance(truth, prediction), edit_distance)


@pytest.mark.parametrize(
    "value_range,num_elements",
    [
        ([0, 10], 5),
        ([0, 10], 1),
        ([0, 10], 10),
        ([0, 2], 100),
    ],
)
def test_mean_absolute_error(value_range, num_elements):
    t = np.random.randint(value_range[0], value_range[1], size=num_elements)
    p = np.random.randint(value_range[0], value_range[1], size=num_elements)

    np.testing.assert_almost_equal(
        audmetric.mean_absolute_error(t, p),
        sklearn.metrics.mean_absolute_error(t, p),
    )

    t = pd.Series(t).astype("Int64")
    t = pd.Series(t).astype("Int64")

    np.testing.assert_almost_equal(
        audmetric.mean_absolute_error(t, p),
        sklearn.metrics.mean_absolute_error(t, p),
    )


@pytest.mark.parametrize(
    "value_range,num_elements",
    [
        ([0, 10], 5),
        ([0, 10], 1),
        ([0, 10], 10),
        ([0, 2], 100),
    ],
)
def test_mean_squared_error(value_range, num_elements):
    t = np.random.randint(value_range[0], value_range[1], size=num_elements)
    p = np.random.randint(value_range[0], value_range[1], size=num_elements)

    np.testing.assert_almost_equal(
        audmetric.mean_squared_error(t, p),
        sklearn.metrics.mean_squared_error(t, p),
    )

    t = pd.Series(t).astype("Int64")
    t = pd.Series(t).astype("Int64")

    np.testing.assert_almost_equal(
        audmetric.mean_absolute_error(t, p),
        sklearn.metrics.mean_absolute_error(t, p),
    )


@pytest.mark.parametrize(
    "truth,prediction",
    [
        (
            np.random.randint(0, 10, size=5),
            np.random.randint(0, 10, size=5),
        ),
        (
            pd.Series(np.random.randint(0, 10, size=5)).astype("Int64"),
            pd.Series(np.random.randint(0, 10, size=5)).astype("Int64"),
        ),
        (
            np.random.randint(0, 10, size=1),
            np.random.randint(0, 10, size=1),
        ),
        (
            np.random.randint(0, 10, size=10),
            np.random.randint(0, 10, size=10),
        ),
        (
            np.random.randint(0, 2, size=100),
            np.random.randint(0, 2, size=100),
        ),
        (
            np.array([]),
            np.array([]),
        ),
        (
            np.zeros(10),
            np.zeros(10),
        ),
    ],
)
def test_pearson_cc(truth, prediction):
    if len(prediction) < 2 or prediction.std() == 0:
        pcc = np.nan
    else:
        pcc = np.corrcoef(list(truth), list(prediction))[0][1]
    np.testing.assert_almost_equal(
        audmetric.pearson_cc(truth, prediction),
        pcc,
    )


@pytest.mark.parametrize(
    "truth, prediction, labels, zero_division",
    [
        (
            ["a"],
            ["a"],
            None,
            0,
        ),
        (
            ["a"],
            ["b"],
            None,
            0,
        ),
        (
            ["a"],
            ["b"],
            ["a", "b"],
            0,
        ),
        (
            ["a"],
            ["b"],
            ["a", "b"],
            1,
        ),
        (
            ["a", "b"],
            ["b", "a"],
            None,
            0,
        ),
        (
            np.random.randint(0, 10, 5),
            np.random.randint(0, 10, 5),
            None,
            0,
        ),
        (
            pd.Series(np.random.randint(0, 10, 5)).astype("Int64"),
            pd.Series(np.random.randint(0, 10, 5)).astype("Int64"),
            None,
            0,
        ),
        (
            np.random.randint(0, 10, 100),
            np.random.randint(0, 10, 100),
            None,
            0,
        ),
    ],
)
def test_recall_precision_fscore(truth, prediction, labels, zero_division):
    for metric, sklearn_metric in (
        (
            audmetric.unweighted_average_recall,
            sklearn.metrics.recall_score,
        ),
        (
            audmetric.unweighted_average_precision,
            sklearn.metrics.precision_score,
        ),
        (
            audmetric.unweighted_average_fscore,
            sklearn.metrics.f1_score,
        ),
    ):
        result = metric(
            truth,
            prediction,
            labels,
            zero_division=zero_division,
        )
        expected = (
            sklearn_metric(
                list(truth),
                list(prediction),
                average="macro",
                zero_division=zero_division,
            ),
        )
        np.testing.assert_almost_equal(
            result,
            expected,
        )


@pytest.mark.parametrize(
    "truth,prediction,protected_variable,metric,labels,subgroups,"
    "zero_division,expected",
    [
        pytest.param(
            [],
            [],
            [],
            None,
            [],
            [0],
            None,
            {},
            marks=pytest.mark.xfail(raises=ValueError),
        ),
        ([], [], [], audmetric.recall_per_class, [], [], 0.0, {}),
        (
            [1],
            [0],
            [0],
            audmetric.recall_per_class,
            [0, 1],
            [0],
            0.0,
            {0: {0: 0.0, 1: 0.0}},
        ),
        (
            [1],
            [0],
            [0],
            audmetric.precision_per_class,
            [0, 1],
            [0],
            0.0,
            {0: {0: 0.0, 1: 0.0}},
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            audmetric.recall_per_class,
            [0, 1],
            [0, 1],
            np.nan,
            {0: {0: np.nan, 1: 0.0}, 1: {0: np.nan, 1: 1.0}},
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            audmetric.recall_per_class,
            [1],
            [0, 1],
            np.nan,
            {0: {1: np.nan}, 1: {1: 1.0}},
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            audmetric.precision_per_class,
            [0, 1],
            [0, 1],
            np.nan,
            {0: {0: 0.0, 1: np.nan}, 1: {0: np.nan, 1: 1.0}},
        ),
    ],
)
def test_scores_per_subgroup_and_class(
    truth,
    prediction,
    protected_variable,
    metric,
    labels,
    subgroups,
    zero_division,
    expected,
):
    np.testing.assert_equal(
        audmetric.core.utils.scores_per_subgroup_and_class(
            truth,
            prediction,
            protected_variable,
            metric,
            labels=labels,
            subgroups=subgroups,
            zero_division=zero_division,
        ),
        expected,
    )


@pytest.mark.parametrize(
    "truth,prediction,protected_variable,labels,subgroups,metric,reduction,expected",
    [
        (
            [],
            [],
            [],
            None,
            None,
            audmetric.fscore_per_class,
            lambda x: abs(x[0] - x[1]),
            np.nan,
        ),
        (
            [0],
            [0],
            [0],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            np.nan,
        ),
        pytest.param(
            [0, 0],
            [0],
            [0],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            None,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
        pytest.param(
            [0, 0],
            [0, 0],
            [0, 0],
            None,
            [0, 1],
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            None,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
        (
            [0, 0],
            [0, 0],
            [0, 1],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            0.0,
        ),
        (
            [0, 1],
            [0, 0],
            [0, 1],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            np.nan,
        ),
        (
            [0, 1],
            [0, 0],
            [0, 1],
            None,
            None,
            audmetric.precision_per_class,
            lambda x: abs(x[0] - x[1]),
            1.0,
        ),
        (
            [0, 1],
            [0, 0],
            [0, 1],
            [0, 1, 2, 3],
            None,
            audmetric.precision_per_class,
            lambda x: abs(x[0] - x[1]),
            1.0,
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            1.0,
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: x[0] - x[1],
            -1.0,
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            None,
            [1, 0],
            audmetric.recall_per_class,
            lambda x: x[0] - x[1],
            1.0,
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            None,
            [1, 0],
            audmetric.fscore_per_class,
            lambda x: abs(x[0] - x[1]),
            1.0,
        ),
        (
            [1, 1],
            [0, 1],
            [0, 1],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            1.0,
        ),
        (
            [1, 1, 2],
            [0, 1, 2],
            [0, 1, 1],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            1.0,
        ),
        (
            [1, 1, 2, 2],
            [0, 1, 2, 2],
            [0, 1, 1, 0],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: abs(x[0] - x[1]),
            0.5,
        ),
        (
            [1, 1, 2, 2],
            [0, 1, 2, 2],
            [0, 1, 1, 0],
            None,
            None,
            audmetric.recall_per_class,
            lambda x: x[0] - x[1],
            -0.5,
        ),
        (
            [0, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 2, 3],
            None,
            None,
            audmetric.recall_per_class,
            np.std,
            0.5,
        ),
    ],
)
def test_unweighted_average_bias(
    truth,
    prediction,
    protected_variable,
    labels,
    subgroups,
    metric,
    reduction,
    expected,
):
    np.testing.assert_equal(
        audmetric.unweighted_average_bias(
            truth,
            prediction,
            protected_variable,
            labels=labels,
            subgroups=subgroups,
            metric=metric,
            reduction=reduction,
        ),
        expected,
    )


def test_recall_precision_fscore_nan():
    truth = ["a", "b"]
    prediction = ["a", "a"]
    labels = ["a", "b", "c"]

    for metric in (
        audmetric.unweighted_average_recall,
        audmetric.unweighted_average_precision,
        audmetric.unweighted_average_fscore,
    ):
        result = metric(
            truth,
            prediction,
            labels,
            zero_division=np.nan,
        )
        np.testing.assert_equal(result, np.nan)

    result = audmetric.recall_per_class(
        truth,
        prediction,
        labels,
        zero_division=np.nan,
    )
    np.testing.assert_equal(result, {"a": 1.0, "b": 0.0, "c": np.nan})

    result = audmetric.precision_per_class(
        truth,
        prediction,
        labels,
        zero_division=np.nan,
    )
    np.testing.assert_equal(result, {"a": 0.5, "b": np.nan, "c": np.nan})

    result = audmetric.fscore_per_class(
        truth,
        prediction,
        labels,
        zero_division=np.nan,
    )
    np.testing.assert_equal(result, {"a": 2 / 3, "b": 0.0, "c": np.nan})


@pytest.mark.parametrize(
    "truth, prediction, labels, zero_division, expected",
    [
        (
            ["a"],
            ["a"],
            ["a", "b"],
            np.nan,
            np.nan,
        ),
        (
            ["a"],
            ["a"],
            ["a", "b"],
            0,
            0.5,
        ),
        (
            ["a"],
            ["a"],
            ["a", "b"],
            1,
            1,
        ),
    ],
)
def test_unweighted_average_zero_division(
    truth, prediction, labels, zero_division, expected
):
    for metric in (
        audmetric.unweighted_average_recall,
        audmetric.unweighted_average_precision,
        audmetric.unweighted_average_fscore,
    ):
        result = metric(
            truth,
            prediction,
            labels,
            zero_division=zero_division,
        )
        np.testing.assert_equal(result, expected)


@pytest.mark.parametrize(
    "weights,num_elements,to_string",
    [
        (
            [
                [0, 1, 2],
                [1, 0, 1],
                [2, 1, 0],
            ],
            5,
            False,
        ),
        (
            [
                [0, 1, 2],
                [1, 0, 1],
                [2, 1, 0],
            ],
            5,
            True,
        ),
        pytest.param(  # shape of cm and weights do not match
            [
                [0, 1, 2],
                [1, 0, 1],
            ],
            5,
            False,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_weighted_confusion_error(weights, num_elements, to_string):
    n = len(weights)
    t = np.zeros(num_elements, dtype=int)
    t[:n] = range(n)
    p = np.random.randint(0, len(weights), size=num_elements)

    if to_string:
        t = [str(w) for w in t]
        p = [str(w) for w in p]

    wce = audmetric.weighted_confusion_error(t, p, weights)
    cm = audmetric.confusion_matrix(t, p, normalize=True)
    weights = weights / np.sum(weights)
    np.testing.assert_equal(
        wce,
        float(np.sum(cm * weights)),
    )


@pytest.mark.parametrize(
    "truth,prediction,wer",
    [
        ([[]], [[]], 0),
        ([[None]], [[]], 1.0),
        ([[None]], [["lorem"]], 1.0),
        ([[None]], [["lorem", "ipsum"]], 1.0),
        ([["lorem"]], [[]], 1),
        ([[]], [["lorem"]], 1),
        ([["lorem", "ipsum"]], [["lorem"]], 0.5),
        ([["lorem"]], [["lorem", "ipsum"]], 0.5),
        ([["lorem"]], [["lorem"]], 0),
        ([["lorem", "ipsum"]], [["lorm", "ipsum"]], 0.5),
        (
            [["lorem", "ipsum"], ["north", "wind", "and", "sun"]],
            [["lorm", "ipsum"], ["north", "wind"]],
            0.5,
        ),
        pytest.param(
            [["lorem"], []],
            [[]],
            0.0,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_word_error_rate_longest(truth, prediction, wer):
    np.testing.assert_equal(
        audmetric.word_error_rate(truth, prediction, norm="longest"), wer
    )


@pytest.mark.parametrize(
    "truth,prediction,wer",
    [
        ([[]], [[]], 0),
        ([[None]], [[]], 1.0),
        ([[None]], [["lorem"]], 1.0),
        ([[None]], [["lorem", "ipsum"]], 2.0),
        ([["lorem"]], [[]], 1),
        ([[]], [["lorem"]], 1),
        ([["lorem", "ipsum"]], [["lorem"]], 0.5),
        ([["lorem"]], [["lorem", "ipsum"]], 1.0),
        ([["lorem"]], [["lorem"]], 0),
        ([["lorem", "ipsum"]], [["lorm", "ipsum"]], 0.5),
        (
            [["lorem", "ipsum"], ["north", "wind", "and", "sun"]],
            [["lorm", "ipsum"], ["north", "wind"]],
            0.5,
        ),
        pytest.param(
            [["lorem"], []],
            [[]],
            0.0,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_word_error_rate_truth(truth, prediction, wer):
    """Tests for symmetric word error rate.

    Currently it contains the uncontroversial, i.e passing tests.
    """
    np.testing.assert_equal(
        audmetric.word_error_rate(truth, prediction, norm="truth"), wer
    )


@pytest.mark.parametrize(
    "truth,prediction,norm,wer",
    [
        ([[]], [[]], "truth", 0),
        ([["lorem"]], [[]], "truth", 1.0),
        ([[]], [["lorem"]], "truth", 1.0),
        ([["lorem"]], [["lorem"]], "truth", 0),
        ([["lorem", "ipsum"]], [["lorm", "ipsum"]], "truth", 0.5),
        # corpus-level pools errors: (1 + 2) / (2 + 4) = 0.5
        (
            [["lorem", "ipsum"], ["north", "wind", "and", "sun"]],
            [["lorm", "ipsum"], ["north", "wind"]],
            "truth",
            0.5,
        ),
        # differs from sample-level: sample=(1/1 + 0/4)/2=0.5, corpus=1/5=0.2
        (
            [["a"], ["b", "c", "d", "e"]],
            [["x"], ["b", "c", "d", "e"]],
            "truth",
            0.2,
        ),
        # single empty reference: n=0, total_norm guarded to 1
        ([[None]], [["lorem"]], "truth", 1.0),
        ([[None]], [["lorem", "ipsum"]], "truth", 2.0),
        # empty reference contributes 0 to denominator: (1 + 0) / (0 + 2) = 0.5
        (
            [[], ["a", "b"]],
            [["x"], ["a", "b"]],
            "truth",
            0.5,
        ),
        # corpus-level with norm="longest"
        (
            [["a"], ["b", "c", "d", "e"]],
            [["x"], ["b", "c", "d", "e"]],
            "longest",
            0.2,
        ),
        ([["hello", "world"]], [["xyz", "moon", "abc"]], "longest", 1.0),
        pytest.param(
            [["lorem"], []],
            [[]],
            "truth",
            0.0,
            marks=pytest.mark.xfail(raises=ValueError),
        ),
    ],
)
def test_word_error_rate_corpus_level(truth, prediction, norm, wer):
    np.testing.assert_almost_equal(
        audmetric.word_error_rate(truth, prediction, corpus_level=True, norm=norm),
        wer,
    )


def test_word_error_rate_corpus_level_single_sample():
    """Corpus-level WER equals sample-level WER for a single sample."""
    truth = [["hello", "world", "foo"]]
    prediction = [["hello", "bar", "baz"]]
    np.testing.assert_almost_equal(
        audmetric.word_error_rate(truth, prediction, corpus_level=True),
        audmetric.word_error_rate(truth, prediction),
    )


def test_word_error_rate_invalid_norm():
    """Test that word_error_rate raises ValueError for invalid norm argument."""
    with pytest.raises(
        ValueError, match=r"'norm' must be one of 'truth', 'longest', got 'foo'"
    ):
        audmetric.word_error_rate([[]], [[]], norm="foo")
