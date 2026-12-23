"""
Retries function calls that fail, and keeps a log of the errors.

Run this file to see an example: python src/handlers/error_handler.py
"""

import logging
import time
from collections import Counter
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Dict, List

try:
    from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError
except ImportError:
    class APIError(Exception):
        pass

    class APITimeoutError(Exception):
        pass

    class RateLimitError(Exception):
        pass

    class APIConnectionError(Exception):
        pass


logger = logging.getLogger("ErrorHandler")


class ErrorHandler:
    """
    Calls functions again when they fail, waiting longer after each attempt.

    Attributes:
        max_retries (int): Maximum number of attempts, including the first one
        backoff_factor (int): Base of the waiting time
        error_log (List[Dict]): All errors, in the order they happened

    Example:
        >>> handler = ErrorHandler(max_retries=3, backoff_factor=2)
        >>> result = handler.with_retry(client.generate_response, messages)
    """

    def __init__(self, max_retries: int = 3, backoff_factor: int = 2):
        """
        Args:
            max_retries: Maximum number of attempts, at least 1
            backoff_factor: Base of the waiting time. After attempt number n the
                handler waits backoff_factor ** (n - 1) seconds.

        Raises:
            ValueError: If max_retries is lower than 1
        """
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")

        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.error_log: List[Dict[str, Any]] = []

        logger.info(
            f"ErrorHandler initialized: max_retries={max_retries}, "
            f"backoff_factor={backoff_factor}"
        )

    def with_retry(self, func: Callable, *args, **kwargs) -> Any:
        """
        Call a function, and call it again if it fails.

        APITimeoutError, RateLimitError and APIConnectionError are retried after
        a pause (1 and 2 seconds with the default settings). Any other APIError,
        such as a wrong key or an unknown model, is raised at once. Any other
        exception is retried without a pause.

        Args:
            func: Function to call
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func

        Returns:
            The value returned by func

        Raises:
            Exception: The error of the last attempt, if all attempts fail
        """
        function_name = getattr(func, '__name__', repr(func))

        for attempt in range(1, self.max_retries + 1):
            is_last = attempt == self.max_retries

            try:
                result = func(*args, **kwargs)

            except (APITimeoutError, RateLimitError, APIConnectionError) as e:
                error_type = type(e).__name__
                self._log_error(error_type, str(e), attempt, function_name, is_final=is_last)

                if is_last:
                    logger.error(
                        f"All {self.max_retries} retry attempts failed for "
                        f"{function_name}: {error_type}"
                    )
                    raise

                wait_time = self.backoff_factor ** (attempt - 1)
                logger.warning(
                    f"Retry {attempt}/{self.max_retries} after {wait_time}s "
                    f"- {error_type}: {str(e)[:100]}"
                )
                time.sleep(wait_time)

            except APIError as e:
                self._log_error(
                    "APIError", str(e), attempt, function_name,
                    is_final=True, is_permanent=True
                )
                logger.error(f"Non-recoverable API error in {function_name}: {e}")
                raise

            except Exception as e:
                error_type = type(e).__name__
                self._log_error(
                    error_type, str(e), attempt, function_name,
                    is_final=True, is_permanent=True
                )
                logger.error(
                    f"Unexpected error in {function_name}: {error_type} - {e}",
                    exc_info=True
                )
                if is_last:
                    raise

            else:
                if attempt > 1:
                    logger.info(f"Success on retry attempt {attempt}/{self.max_retries}")
                return result

    def _log_error(
        self,
        error_type: str,
        message: str,
        attempt: int,
        function_name: str = "unknown",
        is_final: bool = False,
        is_permanent: bool = False
    ) -> None:
        """
        Add an error to the log.

        Args:
            error_type: Name of the exception class
            message: Error message, cut to 500 characters
            attempt: Number of the attempt that failed, starting from 1
            function_name: Name of the function that failed
            is_final: Last attempt, or error that is not transient
            is_permanent: Error that is not transient
        """
        error_entry = {
            'timestamp': datetime.now().isoformat(),
            'error_type': error_type,
            'message': message[:500],
            'attempt': attempt,
            'max_attempts': self.max_retries,
            'function': function_name,
            'is_final': is_final,
            'is_permanent': is_permanent
        }

        self.error_log.append(error_entry)
        logger.debug(f"Error logged: {error_entry}")

    def get_error_report(self, max_entries: int = 20) -> str:
        """
        Describe the most recent errors.

        Args:
            max_entries: Maximum number of errors to include

        Returns:
            Text with one block per error and the count of each error type
        """
        if not self.error_log:
            return "No errors recorded."

        recent_errors = self.error_log[-max_entries:]

        lines = [
            "",
            "=" * 70,
            "ERROR REPORT",
            "=" * 70,
            f"Total errors logged: {len(self.error_log)}",
            f"Showing last {len(recent_errors)} entries",
            "=" * 70,
            ""
        ]

        for i, err in enumerate(recent_errors, 1):
            if err['is_permanent']:
                status = "NON-RECOVERABLE"
            elif err['is_final']:
                status = "FINAL ATTEMPT FAILED"
            else:
                status = "Retrying..."

            lines += [
                f"Entry {i}:",
                f"Timestamp: {err['timestamp']}",
                f"Error Type: {err['error_type']} "
                f"(Attempt {err['attempt']}/{err['max_attempts']})",
                f"Status: {status}",
                f"Function: {err['function']}",
                f"Message: {err['message']}",
                "-" * 70,
                ""
            ]

        lines += ["=" * 70, "SUMMARY STATISTICS", "=" * 70]

        error_types = Counter(err['error_type'] for err in recent_errors)
        lines += [f"  {error_type}: {count}" for error_type, count in error_types.most_common()]

        lines += ["=" * 70, ""]

        return "\n".join(lines)

    def clear_log(self) -> None:
        """Delete all errors from the log."""
        num_cleared = len(self.error_log)
        self.error_log.clear()
        logger.info(f"Error log cleared ({num_cleared} entries removed)")

    def get_error_count(self) -> int:
        """Return the number of errors in the log."""
        return len(self.error_log)

    def get_error_stats(self) -> Dict[str, int]:
        """
        Count the errors of each type.

        Example:
            >>> handler.get_error_stats()
            {'APITimeoutError': 5, 'RateLimitError': 2, 'APIError': 1}
        """
        return dict(Counter(err['error_type'] for err in self.error_log))


def retry_on_error(max_retries: int = 3, backoff_factor: int = 2):
    """
    Decorator that runs a function through ErrorHandler.with_retry.

    Args:
        max_retries: Maximum number of attempts
        backoff_factor: Base of the waiting time

    Example:
        >>> @retry_on_error(max_retries=5)
        ... def call_api(model, messages):
        ...     return client.chat.completions.create(model=model, messages=messages)
        >>> result = call_api("qwen3", messages)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            handler = ErrorHandler(max_retries=max_retries, backoff_factor=backoff_factor)
            return handler.with_retry(func, *args, **kwargs)
        return wrapper
    return decorator


def main():
    """Show the retries with a function that fails twice and then succeeds."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    print("=" * 70)
    print("ERROR HANDLER DEMO")
    print("=" * 70)

    handler = ErrorHandler(max_retries=3, backoff_factor=2)
    calls = []

    def flaky_api_call(fail_count: int) -> Dict[str, str]:
        calls.append(None)

        if len(calls) <= fail_count:
            print(f"  [Simulated failure {len(calls)}/{fail_count}]")
            raise APITimeoutError("Simulated timeout error")

        print(f"  [Success on attempt {len(calls)}]")
        return {"status": "success", "data": "API response"}

    print("\nTesting successful retry...")
    result = handler.with_retry(flaky_api_call, fail_count=2)
    print(f"Result: {result}")

    print("\nError Report:")
    print(handler.get_error_report())

    print("Error Statistics:")
    for error_type, count in handler.get_error_stats().items():
        print(f"  {error_type}: {count}")

    print("\n" + "=" * 70)
    print("Demo complete!")


if __name__ == "__main__":
    main()
