#!/usr/bin/env node
/**
 * CLI bridge: forwards every argument, unchanged and without a shell, to the
 * Python `skskills` CLI (pip install skskills).
 * Usage: skskills-js --help
 */

const { spawnSync } = require("child_process");

const r = spawnSync("skskills", process.argv.slice(2), { stdio: "inherit" });
if (r.error) {
  if (r.error.code === "ENOENT") {
    console.error("skskills not found on PATH. Install the Python package: pip install skskills");
    process.exit(127);
  }
  throw r.error;
}
process.exit(r.status === null ? 1 : r.status);
