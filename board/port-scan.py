#!/usr/bin/env python3
"""port-scan.py [--block HTTP ...] [--ports P,P,...] [LO HI] [--timeout S] [--host H] [--json FILE]: which loopback TCP
ports this host drops. For each port asked that is free, listen on H:PORT (default 127.0.0.1) and connect to it with an
S s timeout (default 0.3): a connect that times out is a dropped port (the SYN never reaches the local listener: a host
rule such as Kubernetes' NodePort DNAT, which takes ports of 30000-32767 on a host that runs it); a port that cannot be
bound is in use (not judged); any other connect error is listed apart.
--block HTTP (repeatable) asks for a TokenSpeed server's whole port block, TokenSpeed's port layout: HTTP - 90 (its
distributed-init port) to HTTP + 1000 (its NCCL port, drawn 100-1000 above HTTP); LO HI a range; --ports a list.
Prints the dropped, in-use and error ports (and with --json writes them with the ports asked); exit 0 when no port
asked is dropped, 1 when one is, 2 on a usage error. Importable: scan(ports, host, timeout, connect) -> dict."""
import argparse, json, socket, sys

BLOCK_BELOW, BLOCK_ABOVE = 90, 1000  # a TokenSpeed server's block: HTTP - 90 .. HTTP + 1000


def block(http):
    return list(range(http - BLOCK_BELOW, http + BLOCK_ABOVE + 1))


def _connect(host, port, timeout):
    c = socket.socket()
    c.settimeout(timeout)
    try:
        c.connect((host, port))
    finally:
        c.close()


def scan(ports, host="127.0.0.1", timeout=0.3, connect=None):
    """{dropped, in_use, error: {port: message}, checked}: each free port listened on and connected to (by CONNECT,
    default this module's _connect)."""
    connect = connect or _connect
    out = {"dropped": [], "in_use": [], "error": {}, "checked": 0}
    for port in ports:
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            s.listen(4)
        except OSError:
            out["in_use"].append(port)
            s.close()
            continue
        try:
            out["checked"] += 1
            connect(host, port, timeout)
        except (socket.timeout, TimeoutError):
            out["dropped"].append(port)
        except OSError as e:
            out["error"][port] = f"{type(e).__name__}: {e}"
        finally:
            s.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("range", nargs="*", type=int, metavar="LO HI")
    ap.add_argument("--block", type=int, action="append", default=[], metavar="HTTP")
    ap.add_argument("--ports", default="", metavar="P,P,...")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--timeout", type=float, default=0.3)
    ap.add_argument("--json", metavar="FILE")
    a = ap.parse_args(argv)
    ports = []
    if a.range:
        if len(a.range) != 2 or not 0 < a.range[0] <= a.range[1] < 65536:
            ap.error("LO HI: two ports, 0 < LO <= HI < 65536")
        ports += range(a.range[0], a.range[1] + 1)
    for h in a.block:
        if not BLOCK_BELOW < h < 65536 - BLOCK_ABOVE:
            ap.error(f"--block {h}: an HTTP port whose block fits in 1-65535")
        ports += block(h)
    try:
        ports += [int(p) for p in a.ports.split(",") if p]
    except ValueError:
        ap.error(f"--ports {a.ports}: comma-separated ports")
    if not ports:
        ap.error("give LO HI, --block HTTP or --ports")
    if any(not 0 < p < 65536 for p in ports):
        ap.error("ports are 1-65535")
    ports = sorted(set(ports))
    r = scan(ports, a.host, a.timeout)
    print(f"asked {len(ports)} ports {ports[0]}-{ports[-1]} on {a.host}, checked {r['checked']}")
    print("timed-out ports", r["dropped"])
    print("in use", r["in_use"])
    if r["error"]:
        print("other connect errors", r["error"])
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"host": a.host, "timeout_s": a.timeout, "asked": [ports[0], ports[-1], len(ports)],
                       "blocks": a.block, **r}, f, indent=1, sort_keys=True)
    return 1 if r["dropped"] else 0


if __name__ == "__main__":
    sys.exit(main())
