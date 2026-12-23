"""
Unit tests for the ErrorHandler module.

Retries, waiting times, error log and statistics.
Run: pytest tests/unit/test_error_handler.py -v
"""

from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError

from generative_ai_project.src.handlers import error_handler
from generative_ai_project.src.handlers.error_handler import ErrorHandler, retry_on_error


def timeout_error(message="Timeout"):
    return APITimeoutError(message)


def rate_limit_error(message="Rate limit exceeded"):
    return RateLimitError(message, response=MagicMock(), body=MagicMock())


def connection_error(message="Connection failed"):
    return APIConnectionError(message=message, request=MagicMock())


class FlakyFunction:
    """Function that raises the given errors, one per call, and then succeeds."""

    __name__ = 'flaky_function'

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "success"


class TestErrorHandlerInitialization:
    """Test ErrorHandler initialization and configuration"""

    def test_default_initialization(self):
        """Test initialization with default parameters"""
        handler = ErrorHandler()
        assert handler.max_retries == 3
        assert handler.backoff_factor == 2
        assert len(handler.error_log) == 0

    def test_custom_parameters(self):
        """Test initialization with custom parameters"""
        handler = ErrorHandler(max_retries=5, backoff_factor=3)
        assert handler.max_retries == 5
        assert handler.backoff_factor == 3

    def test_error_log_starts_empty(self):
        """Test that error log starts empty"""
        handler = ErrorHandler()
        assert handler.get_error_count() == 0
        assert handler.get_error_stats() == {}


class TestRetryLogic:
    """Test retry behavior for different error types"""

    def test_successful_call_no_retry(self, waits):
        """Test that successful calls don't trigger retry"""
        handler = ErrorHandler(max_retries=3)
        func = FlakyFunction()

        assert handler.with_retry(func) == "success"
        assert func.calls == 1
        assert handler.get_error_count() == 0
        assert waits == []

    def test_arguments_are_passed(self):
        """Test that positional and keyword arguments reach the function"""
        handler = ErrorHandler()
        assert handler.with_retry(lambda x, y=0: (x, y), 1, y=2) == (1, 2)

    def test_retry_on_timeout_error(self):
        """Test retry logic on APITimeoutError"""
        handler = ErrorHandler(max_retries=3, backoff_factor=1)
        func = FlakyFunction(timeout_error(), timeout_error())

        assert handler.with_retry(func) == "success"
        assert func.calls == 3
        assert handler.get_error_count() == 2

    def test_retry_on_rate_limit_error(self):
        """Test retry logic on RateLimitError"""
        handler = ErrorHandler(max_retries=3, backoff_factor=1)
        func = FlakyFunction(rate_limit_error())

        assert handler.with_retry(func) == "success"
        assert func.calls == 2

    def test_retry_on_connection_error(self):
        """Test retry logic on APIConnectionError"""
        handler = ErrorHandler(max_retries=3, backoff_factor=1)
        func = FlakyFunction(connection_error())

        assert handler.with_retry(func) == "success"
        assert func.calls == 2

    def test_max_retries_exceeded(self):
        """Test that max retries are respected"""
        handler = ErrorHandler(max_retries=2, backoff_factor=1)
        func = FlakyFunction(timeout_error(), timeout_error(), timeout_error())

        with pytest.raises(APITimeoutError):
            handler.with_retry(func)

        assert func.calls == 2
        assert handler.get_error_count() == 2

    def test_other_api_error_no_retry(self, waits):
        """Test that an API error that is not transient is raised at once"""
        handler = ErrorHandler(max_retries=3)
        func = FlakyFunction(APIError("Invalid key", request=MagicMock(), body=None))

        with pytest.raises(APIError, match="Invalid key"):
            handler.with_retry(func)

        assert func.calls == 1
        assert waits == []
        assert handler.error_log[0]['is_permanent'] is True

    def test_unexpected_error_retried_without_pause(self, waits):
        """Test that errors outside the API are retried up to max_retries, without waiting"""
        handler = ErrorHandler(max_retries=3, backoff_factor=1)
        func = FlakyFunction(ValueError("a"), ValueError("b"), ValueError("c"))

        with pytest.raises(ValueError, match="c"):
            handler.with_retry(func)

        assert func.calls == 3
        assert handler.get_error_count() == 3
        assert waits == []

    def test_unexpected_error_logged(self):
        """Test that unexpected errors are logged"""
        handler = ErrorHandler(max_retries=2, backoff_factor=1)

        with pytest.raises(ValueError):
            handler.with_retry(FlakyFunction(ValueError("a"), ValueError("b")))

        assert handler.get_error_stats() == {'ValueError': 2}


class TestExponentialBackoff:
    """Test the waiting time between attempts"""

    def test_exponential_backoff_delays(self, waits):
        """Test that each pause is longer than the one before"""
        handler = ErrorHandler(max_retries=4, backoff_factor=2)
        func = FlakyFunction(*[timeout_error() for _ in range(4)])

        with pytest.raises(APITimeoutError):
            handler.with_retry(func)

        # The last attempt has no pause after it
        assert waits == [1, 2, 4]

    def test_backoff_factor_respected(self, waits):
        """Test that backoff factor is applied correctly"""
        handler = ErrorHandler(max_retries=3, backoff_factor=3)

        with pytest.raises(APITimeoutError):
            handler.with_retry(FlakyFunction(*[timeout_error() for _ in range(3)]))

        assert waits == [1, 3]


class TestErrorLogging:
    """Test error logging functionality"""

    def test_error_logged_on_retry(self):
        """Test that errors are logged during retry"""
        handler = ErrorHandler(max_retries=2, backoff_factor=1)

        with pytest.raises(APITimeoutError):
            handler.with_retry(FlakyFunction(timeout_error(), timeout_error()))

        assert len(handler.error_log) == 2

        log_entry = handler.error_log[0]
        assert log_entry['error_type'] == 'APITimeoutError'
        # The SDK replaces the message of a timeout with its own
        assert log_entry['message'] == 'Request timed out.'
        assert log_entry['attempt'] == 1
        assert log_entry['is_final'] is False

    def test_final_attempt_marked(self):
        """Test that final retry attempt is marked"""
        handler = ErrorHandler(max_retries=2, backoff_factor=1)

        with pytest.raises(APITimeoutError):
            handler.with_retry(FlakyFunction(timeout_error(), timeout_error()))

        assert handler.error_log[-1]['is_final'] is True

    def test_permanent_error_marked(self):
        """Test that permanent errors are marked"""
        handler = ErrorHandler(max_retries=1)

        with pytest.raises(ValueError):
            handler.with_retry(FlakyFunction(ValueError("Invalid key")))

        assert handler.error_log[0]['is_permanent'] is True

    def test_function_name_logged(self):
        """Test that function name is logged"""
        handler = ErrorHandler(max_retries=1)

        def my_test_function():
            raise timeout_error()

        with pytest.raises(APITimeoutError):
            handler.with_retry(my_test_function)

        assert handler.error_log[0]['function'] == 'my_test_function'


class TestErrorStatistics:
    """Test error statistics and reporting"""

    @pytest.fixture
    def handler(self):
        """Handler that recorded a timeout and then a rate limit error."""
        handler = ErrorHandler(max_retries=2, backoff_factor=1)
        with pytest.raises(RateLimitError):
            handler.with_retry(FlakyFunction(timeout_error(), rate_limit_error()))
        return handler

    def test_error_count(self, handler):
        """Test error count tracking"""
        assert handler.get_error_count() == 2

    def test_error_stats_single_type(self):
        """Test statistics for single error type"""
        handler = ErrorHandler(max_retries=3, backoff_factor=1)

        with pytest.raises(APITimeoutError):
            handler.with_retry(FlakyFunction(*[timeout_error() for _ in range(3)]))

        assert handler.get_error_stats() == {'APITimeoutError': 3}

    def test_error_stats_multiple_types(self, handler):
        """Test statistics for multiple error types"""
        assert handler.get_error_stats() == {'APITimeoutError': 1, 'RateLimitError': 1}

    def test_error_report_generation(self, handler):
        """Test error report generation"""
        report = handler.get_error_report()
        assert 'ERROR REPORT' in report
        assert 'APITimeoutError' in report
        assert 'Request timed out.' in report
        assert 'Rate limit exceeded' in report
        assert 'FINAL ATTEMPT FAILED' in report

    def test_error_report_max_entries(self, handler):
        """Test that only the most recent errors are included"""
        report = handler.get_error_report(max_entries=1)
        assert 'Total errors logged: 2' in report
        assert 'RateLimitError' in report
        assert 'APITimeoutError' not in report

    def test_error_report_empty_log(self):
        """Test error report with no errors"""
        assert 'No errors recorded' in ErrorHandler().get_error_report()

    def test_clear_log(self, handler):
        """Test clearing error log"""
        handler.clear_log()
        assert handler.get_error_count() == 0
        assert len(handler.error_log) == 0


class TestRetryDecorator:
    """Test @retry_on_error decorator"""

    def test_decorator_basic_functionality(self):
        """Test that decorator applies retry logic"""
        flaky = FlakyFunction(timeout_error())

        @retry_on_error(max_retries=3, backoff_factor=1)
        def decorated_func():
            return flaky()

        assert decorated_func() == "success"
        assert flaky.calls == 2

    def test_decorator_preserves_function_name(self):
        """Test that decorator preserves function metadata"""
        @retry_on_error(max_retries=2)
        def my_function():
            """My docstring"""
            return "test"

        assert my_function.__name__ == 'my_function'
        assert my_function.__doc__ == "My docstring"

    def test_decorator_with_arguments(self):
        """Test decorator with function arguments"""
        @retry_on_error(max_retries=2, backoff_factor=1)
        def func_with_args(x, y):
            if x < 5:
                raise timeout_error()
            return x + y

        assert func_with_args(5, y=4) == 9
        with pytest.raises(APITimeoutError):
            func_with_args(3, 4)

    def test_decorator_custom_retry_count(self):
        """Test decorator with custom retry count"""
        flaky = FlakyFunction(timeout_error(), timeout_error(), timeout_error())

        @retry_on_error(max_retries=5, backoff_factor=1)
        def decorated_func():
            return flaky()

        assert decorated_func() == "success"
        assert flaky.calls == 4


class TestEdgeCases:
    """Test edge cases and unusual scenarios"""

    @pytest.mark.parametrize("max_retries", [0, -1])
    def test_zero_max_retries(self, max_retries):
        """Test that at least one attempt is required"""
        with pytest.raises(ValueError, match="max_retries must be >= 1"):
            ErrorHandler(max_retries=max_retries)

    def test_single_attempt(self, waits):
        """Test that one attempt means no retry"""
        handler = ErrorHandler(max_retries=1)

        with pytest.raises(APITimeoutError):
            handler.with_retry(FlakyFunction(timeout_error()))

        assert handler.get_error_count() == 1
        assert waits == []

    def test_successful_after_all_retries(self):
        """Test success on the exact last retry"""
        handler = ErrorHandler(max_retries=3, backoff_factor=1)
        func = FlakyFunction(timeout_error(), timeout_error())

        assert handler.with_retry(func) == "success"
        assert func.calls == 3

    def test_message_truncation(self):
        """Test that long error messages are truncated in log"""
        handler = ErrorHandler(max_retries=1)

        with pytest.raises(ValueError):
            handler.with_retry(FlakyFunction(ValueError("x" * 1000)))

        assert handler.error_log[0]['message'] == "x" * 500

    def test_multiple_calls_accumulate_errors(self):
        """Test that multiple function calls accumulate in error log"""
        handler = ErrorHandler(max_retries=2, backoff_factor=1)

        with pytest.raises(APITimeoutError):
            handler.with_retry(FlakyFunction(timeout_error(), timeout_error()))
        with pytest.raises(RateLimitError):
            handler.with_retry(FlakyFunction(rate_limit_error(), rate_limit_error()))

        assert handler.get_error_stats() == {'APITimeoutError': 2, 'RateLimitError': 2}


def test_example(capsys):
    """Test the example shown when the file is run as a script"""
    error_handler.main()
    output = capsys.readouterr().out
    assert "[Success on attempt 3]" in output
    assert "APITimeoutError: 2" in output
