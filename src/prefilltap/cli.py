import asyncio
import csv
import json
import os
import sys
from pathlib import Path

import click

from . import Probe
from .decompose import decompose
from .sweep import sweep


@click.group()
def cli():
    """prefilltap — decompose LLM serving latency."""


@cli.command()
@click.option("--base-url", required=True)
@click.option("--model", required=True)
@click.option("--prompt", default="The quick brown fox jumps over the lazy dog.")
@click.option("--max-tokens", default=128, show_default=True)
@click.option("--api-key", envvar="OPENAI_API_KEY", default=None)
@click.option("--network-rtt-ms", default=0.0, show_default=True,
              help="Round-trip time to the endpoint, measured separately.")
def probe(base_url, model, prompt, max_tokens, api_key, network_rtt_ms):
    """Single-shot latency probe."""
    p = Probe(base_url, api_key=api_key)
    r = asyncio.run(p.run(model, prompt, max_tokens=max_tokens))
    if r.error:
        click.echo(f"ERROR: {r.error}", err=True)
        sys.exit(1)
    b = decompose(r, network_rtt_ms=network_rtt_ms)
    click.echo(f"total:    {b.total_ms:7.1f} ms")
    click.echo(f"  network:  {b.network_rtt_ms:5.1f} ms ({b.share()['network']*100:5.1f}%)")
    click.echo(f"  queue:    {b.queue_ms:5.1f} ms ({b.share()['queue']*100:5.1f}%)")
    click.echo(f"  prefill:  {b.prefill_ms:5.1f} ms ({b.share()['prefill']*100:5.1f}%)")
    click.echo(f"  decode:   {b.decode_ms:5.1f} ms ({b.share()['decode']*100:5.1f}%)")
    click.echo(f"output_tokens: {r.n_output_tokens}")
    if r.tokens_per_sec:
        click.echo(f"decode tps:    {r.tokens_per_sec:.1f}")


@cli.command()
@click.option("--base-url", required=True)
@click.option("--model", required=True)
@click.option("--input-lengths", default="64,256,1024",
              help="Comma-separated approximate input lengths.")
@click.option("--concurrencies", default="1,4,16")
@click.option("--samples", default=8, show_default=True)
@click.option("--output", default="sweep.csv", show_default=True)
@click.option("--api-key", envvar="OPENAI_API_KEY", default=None)
def sweep_cmd(base_url, model, input_lengths, concurrencies, samples, output, api_key):
    """Sweep input length × concurrency, write CSV."""
    lengths = [int(x) for x in input_lengths.split(",")]
    conc = [int(x) for x in concurrencies.split(",")]
    p = Probe(base_url, api_key=api_key)
    pts = asyncio.run(sweep(p, model, lengths, conc, n_samples=samples))
    with open(output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["input_tokens", "concurrency", "n_samples",
                    "p50_total_ms", "p95_total_ms",
                    "p50_ttft_ms", "p95_ttft_ms",
                    "avg_decode_tps", "error_rate"])
        for pt in pts:
            w.writerow([pt.input_tokens, pt.concurrency, pt.n_samples,
                        round(pt.p50_total_ms, 1), round(pt.p95_total_ms, 1),
                        round(pt.p50_ttft_ms, 1), round(pt.p95_ttft_ms, 1),
                        round(pt.avg_decode_tps, 1), round(pt.error_rate, 3)])
    click.echo(f"wrote {len(pts)} rows to {output}")


# alias
cli.add_command(sweep_cmd, name="sweep")
