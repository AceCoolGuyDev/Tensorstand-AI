"""Send one text Chat Completions request to the local Tensorstand gateway."""

import os
from argparse import ArgumentParser
from getpass import getpass
from time import perf_counter

from openai import APIConnectionError, APIStatusError, DefaultHttpxClient, OpenAI


def print_stream(client: OpenAI, model: str, max_tokens: int, *, first_delta_only: bool) -> int:
    started = perf_counter()
    with client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Explain what an AI gateway does in one short sentence."}
        ],
        stream=True,
        stream_options={"include_usage": True},
        max_completion_tokens=max_tokens,
    ) as stream:
        print(f"HTTP {stream.response.status_code}")
        print(f"X-Tensorstand-Request-ID: {stream.response.headers['X-Tensorstand-Request-ID']}")
        finish_reason = None
        usage = None
        first_delta = last_delta = 0.0
        delta_count = 0
        for chunk in stream:
            if not chunk.choices:
                usage = chunk.usage
                continue
            choice = chunk.choices[0]
            if choice.delta.content:
                last_delta = perf_counter() - started
                if delta_count == 0:
                    first_delta = last_delta
                delta_count += 1
                print(choice.delta.content, end="", flush=True)
                if first_delta_only:
                    print("\nClosing the stream after the first content delta.")
                    return 0
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

    print()
    print(f"Content deltas received: {delta_count}")
    if delta_count:
        print(f"First delta after {first_delta:.3f}s, last after {last_delta:.3f}s")
    if usage is not None:
        print(
            f"Usage: {usage.prompt_tokens} prompt, {usage.completion_tokens} completion, {usage.total_tokens} total"
        )
    if finish_reason is None:
        print("Incomplete stream. No finish reason arrived. Check the matching gateway log.")
        return 1
    print(
        f"Observed finish reason: {finish_reason}. Check the matching gateway log for completion."
    )
    return 0


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="openai/default", help="Configured Tensorstand model alias"
    )
    parser.add_argument("--max-completion-tokens", type=int, default=512, help="Output token cap")
    parser.add_argument("--stream", action="store_true", help="Stream OpenAI text deltas")
    parser.add_argument(
        "--first-delta-only", action="store_true", help="Close after the first content delta"
    )
    args = parser.parse_args()
    if args.first_delta_only and not args.stream:
        parser.error("--first-delta-only requires --stream")

    gateway_key = os.environ.get("TENSORSTAND_CLIENT_KEY") or getpass("Tensorstand gateway key: ")
    if not gateway_key:
        raise SystemExit("A Tensorstand gateway key is required.")

    try:
        with OpenAI(
            base_url="http://127.0.0.1:8000/v1",
            api_key=gateway_key,
            max_retries=0,
            http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False),
        ) as client:
            if args.stream:
                return print_stream(
                    client,
                    args.model,
                    args.max_completion_tokens,
                    first_delta_only=args.first_delta_only,
                )
            response = client.chat.completions.with_raw_response.create(
                model=args.model,
                messages=[{"role": "user", "content": "Reply using only the word ready."}],
                max_completion_tokens=args.max_completion_tokens,
            )
            print(f"HTTP {response.status_code}")
            print(f"X-Tensorstand-Request-ID: {response.headers['X-Tensorstand-Request-ID']}")
            completion = response.parse()
            print(f"Completion ID: {completion.id}")
            print(completion.choices[0].message.content)
    except APIStatusError as error:
        print(f"HTTP {error.status_code} {error.code or 'HTTP error'}")
        if request_id := error.response.headers.get("X-Tensorstand-Request-ID"):
            print(f"X-Tensorstand-Request-ID: {request_id}")
        if retry_after := error.response.headers.get("Retry-After"):
            print(f"Retry-After: {retry_after}")
        return 1
    except APIConnectionError:
        print("Tensorstand connection error. Check the gateway log for the request ID, if shown.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
