"""The lab server's REST API, on Python's standard library HTTP server (no dependency beyond Vantage itself: the server
reads published projects with core.project_dir to compare versions and pool fleets).

Run it:  vantage --lab-server ROOT [--host 127.0.0.1] [--port 8765]   (or python -m vantage.lab serve --root ROOT)
First:   python -m vantage.lab init --root ROOT --team my-team         prints the first admin token, once
Tokens:  python -m vantage.lab token --root ROOT --team other-team --role member --name alice
Backup:  python -m vantage.lab backup --root ROOT DEST                  (consistent while serving)

Auth: every request but /api/v1/health carries "Authorization: Bearer <token>". 401: no or a bad token; 403: the
token's team or role may not do this; 404: no such thing; 409: a conflict (a version published since, a name taken);
413: too large. Bodies and answers are JSON (blobs: raw bytes).

TLS: the server listens on 127.0.0.1 and speaks plain HTTP by default. To reach it from other machines either give it
a certificate (`--cert FULLCHAIN.pem --key PRIVKEY.pem`: it then speaks HTTPS itself, TLS 1.2 or newer, with Python's
ssl module) or put a reverse proxy in front that terminates HTTPS, e.g. Caddy (automatic certificates):

    lab.example.org {
        reverse_proxy 127.0.0.1:8765
    }

or nginx (with a certificate): `location / { proxy_pass http://127.0.0.1:8765; client_max_body_size 1g;
proxy_request_buffering off; }` inside a `listen 443 ssl` server block. Tokens travel in a header: never expose the
plain HTTP port beyond the machine (--host 0.0.0.0 without --cert prints a warning, and the client refuses plain
http to another machine unless VANTAGE_LAB_ALLOW_HTTP=1).

Limits (docs/security.md): a connection that sends or takes nothing for --timeout seconds (60) is closed; each token
gets --rate-limit requests a minute (1200; 0: no limit), then 429 with Retry-After (the client waits and asks
again); a JSON body over --max-json-mb (64) or a file over --max-blob-mb is 413, a request line over 8 kB 414;
a token made with --days N stops working after N days. Files are sent in pieces, never read into memory whole.

Endpoints (all under /api/v1):
    GET    health                                   {service, api, version} (no token)
    GET    whoami                                   the token's team and role
    GET    projects                                 projects the team can read
    POST   projects                                 {name, readers?, share_fleet?, share_records?} register (member)
    GET    projects/TEAM/NAME                       one project, its head
    PATCH  projects/TEAM/NAME                       {readers?, share_fleet?, share_records?, name?} (its team)
    GET    projects/TEAM/NAME/versions              the history
    POST   projects/TEAM/NAME/versions              {manifest: {path: sha256}, message, parent, content_sha256}
    GET    projects/TEAM/NAME/versions/REF          a version and its manifest (REF: number, head, digest)
    GET    projects/TEAM/NAME/compare?a=REF&b=REF   the semantic diff (core.project_dir.diff) and its text
    POST   blobs/missing                            {sha256: [...]} -> {missing: [...]}
    PUT    blobs/SHA256                             upload one file (member); its SHA-256 must be its name
    GET    blobs/SHA256                             a file of a version the team can read
    GET    fleet/pool?projects=A,B                  pooled fleet inputs (core.fleet_twin.pool_source) of the
                                                    projects the team can read whose fleets are shared
    POST   records                                  {project, records: [...]} anonymised perception records
    GET    records?after=SEQ&limit=N                every record of the lab, oldest first
    GET    teams, POST teams {name}, GET tokens, POST tokens {team, role, name, days?}, DELETE tokens/ID,
           GET stats (admin)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import API_VERSION, DEFAULT_PORT, ROLES, SERVICE
from .store import LabError, LabStore, Principal

MAX_JSON = 64 << 20
MAX_BLOB = 1 << 30
MAX_SMALL_JSON = 4 << 20            # bodies that are a few fields or a list of hashes (never a manifest or records)
MAX_URL = 8192                      # a request line longer than this is refused (414)
SOCKET_TIMEOUT = 60.0               # seconds a connection may send or take nothing before it is closed
RATE_LIMIT = 1200                   # requests a minute per token (0: no limit); a publish of many files stays under
CHUNK = 1 << 20
PROJECT = r'projects/(?P<pid>[a-z0-9][a-z0-9._-]{0,62}/[a-z0-9][a-z0-9._-]{0,62})'


def _version() -> str:
    try:
        from .. import __version__
        return __version__
    except Exception:                                 # noqa: BLE001
        return ''


class _ProjectCache:
    """Projects loaded from versions (by digest), for compare and the pooled fleet: the last few."""

    def __init__(self, n=8):
        self.n, self.d, self.lock = n, {}, threading.Lock()

    def get(self, store: LabStore, doc: dict):
        with self.lock:
            p = self.d.get(doc['digest'])
            if p is not None:
                return p
        from ..core import project_dir as PD
        p = PD.project_from_files(store.version_files(doc), what=f'{doc["project"]} version {doc["number"]}')
        with self.lock:
            self.d[doc['digest']] = p
            while len(self.d) > self.n:
                self.d.pop(next(iter(self.d)))
        return p


def validate_record(doc) -> list:
    """A perception record the lab accepts: valid (core.perf_model.validate_record) and anonymised."""
    from ..core import perf_model as PM
    errs = PM.validate_record(doc)
    if not errs and not doc.get('anonymised'):
        errs = ['not anonymised (core.perf_model.anonymise): the lab takes no names or paths']
    return errs


class RateLimiter:
    """Requests a minute per key (a token's id): a token bucket of `per_min` that refills evenly. take() is 0.0 when
    the request may go, else the seconds until the next one may."""

    def __init__(self, per_min: float, clock=time.monotonic):
        self.per_min = float(per_min)
        self.clock = clock
        self.lock = threading.Lock()
        self.buckets = {}                              # key -> [tokens left, time of the last refill]

    def take(self, key, cost: float = 1.0) -> float:
        if self.per_min <= 0:
            return 0.0
        now = self.clock()
        with self.lock:
            b = self.buckets.get(key)
            if b is None:
                if len(self.buckets) > 20000:          # full buckets carry nothing: forget them
                    self.buckets = {k: v for k, v in self.buckets.items()
                                    if v[0] + (now - v[1]) * self.per_min / 60.0 < self.per_min}
                b = self.buckets[key] = [self.per_min, now]
            b[0] = min(self.per_min, b[0] + (now - b[1]) * self.per_min / 60.0)
            b[1] = now
            if b[0] >= cost:
                b[0] -= cost
                return 0.0
            return (cost - b[0]) * 60.0 / self.per_min


class LabServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, store: LabStore, max_blob: int = MAX_BLOB, quiet: bool = False,
                 timeout_s: float = SOCKET_TIMEOUT, rate_limit: float = RATE_LIMIT, max_json: int = MAX_JSON,
                 cert: str | None = None, key: str | None = None):
        super().__init__(addr, LabHandler)
        self.store = store
        self.max_blob = int(max_blob)
        self.max_json = int(max_json)
        self.quiet = quiet
        self.cache = _ProjectCache()
        self.timeout_s = float(timeout_s) if timeout_s and timeout_s > 0 else None
        self.rate = RateLimiter(rate_limit)
        self.tls = bool(cert)
        if cert:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(cert, key or None)
            # the handshake is done in the request's own thread (LabHandler.setup), under the socket timeout: a
            # client that connects and says nothing never holds up the others
            self.socket = ctx.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f'{"https" if self.tls else "http"}://{host}:{port}'

    def handle_error(self, request, client_address):
        if not self.quiet:                             # a dropped or timed-out connection is not worth a traceback
            exc = sys.exc_info()[1]
            if isinstance(exc, (OSError, ssl.SSLError)):
                sys.stderr.write(f'{client_address[0]}: connection closed ({type(exc).__name__})\n')
            else:
                super().handle_error(request, client_address)


class LabHandler(BaseHTTPRequestHandler):
    server: LabServer
    protocol_version = 'HTTP/1.1'
    server_version = f'{SERVICE}/{API_VERSION}'

    ROUTES = [
        ('GET', r'health', 'health', False),
        ('GET', r'whoami', 'whoami', True),
        ('GET', r'projects', 'list_projects', True),
        ('POST', r'projects', 'register', True),
        ('GET', PROJECT, 'get_project', True),
        ('PATCH', PROJECT, 'patch_project', True),
        ('GET', PROJECT + r'/versions', 'list_versions', True),
        ('POST', PROJECT + r'/versions', 'publish', True),
        ('GET', PROJECT + r'/versions/(?P<ref>[A-Za-z0-9]{1,64})', 'get_version', True),
        ('GET', PROJECT + r'/compare', 'compare', True),
        ('POST', r'blobs/missing', 'missing', True),
        ('PUT', r'blobs/(?P<sha>[0-9a-f]{64})', 'put_blob', True),
        ('GET', r'blobs/(?P<sha>[0-9a-f]{64})', 'get_blob', True),
        ('GET', r'fleet/pool', 'fleet_pool', True),
        ('POST', r'records', 'post_records', True),
        ('GET', r'records', 'get_records', True),
        ('GET', r'teams', 'list_teams', True),
        ('POST', r'teams', 'add_team', True),
        ('GET', r'tokens', 'list_tokens', True),
        ('POST', r'tokens', 'add_token', True),
        ('DELETE', r'tokens/(?P<tid>\d+)', 'revoke_token', True),
        ('GET', r'stats', 'stats', True),
    ]
    _COMPILED = [(m, re.compile(rf'^/api/v{API_VERSION}/{p}/?$'), h, a) for m, p, h, a in ROUTES]

    # ---------------------------------------------------------------- plumbing
    def setup(self):
        self.timeout = self.server.timeout_s           # StreamRequestHandler puts it on the socket: every read and
        super().setup()                                # write of this connection gives up after it
        if self.server.tls:
            self.connection.do_handshake()

    def log_message(self, fmt, *args):
        if not self.server.quiet:
            sys.stderr.write(f'{self.log_date_time_string()} {self.address_string()} {fmt % args}\n')

    def _send(self, status: int, body: bytes, ctype='application/json', headers=None):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _json(self, status: int, doc):
        self._send(status, json.dumps(doc, ensure_ascii=False, allow_nan=False, default=str).encode('utf-8'))

    def _error(self, status: int, message: str, **extra):
        headers = {'WWW-Authenticate': 'Bearer realm="vantage-lab"'} if status == 401 else None
        if status == 429 and 'retry_after' in extra:
            headers = {'Retry-After': f'{max(float(extra["retry_after"]), 0.0):.2f}'}
        body = json.dumps({'error': message, 'status': status, **extra}, default=str).encode('utf-8')
        self._send(status, body, headers=headers)

    def _body_json(self, limit: int | None = None):
        n = self._length()
        if n > min(limit or self.server.max_json, self.server.max_json):
            raise LabError(413, 'the request is too large')
        raw = self.rfile.read(n) if n else b''
        if not raw:
            return {}
        try:
            d = json.loads(raw.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            raise LabError(400, 'the body is not JSON') from None
        if not isinstance(d, dict):
            raise LabError(400, 'the body is not a JSON object')
        return d

    def _length(self) -> int:
        if self.headers.get('Transfer-Encoding', '').lower() == 'chunked':
            raise LabError(411, 'send Content-Length (chunked uploads are not taken)')
        try:
            n = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            raise LabError(400, 'bad Content-Length') from None
        if n < 0:
            raise LabError(400, 'bad Content-Length')
        return n

    def _drain(self):
        """Read and drop the body of a request that is refused before its body was read (the rate limit): a client
        still sending a large file then gets the answer, and asks again later, instead of a broken connection."""
        try:
            left = self._length()
        except LabError:
            left = -1
        if left < 0 or left > self.server.max_blob:
            self.close_connection = True
            return
        while left > 0:
            chunk = self.rfile.read(min(left, CHUNK))
            if not chunk:
                break
            left -= len(chunk)

    def _who(self) -> Principal:
        """The request's principal, within its token's requests a minute (else 429 with Retry-After)."""
        auth = self.headers.get('Authorization', '')
        tok = auth[7:].strip() if auth.lower().startswith('bearer ') else None
        who = self.server.store.authenticate(tok)
        wait = self.server.rate.take(who.token_id)
        if wait > 0:
            raise LabError(429, 'too many requests with this token: slow down', retry_after=round(wait, 2))
        return who

    def _dispatch(self):
        if len(self.path) > MAX_URL:
            self.close_connection = True
            return self._error(414, 'the request address is too long')
        url = urlparse(self.path)
        path = unquote(url.path)
        self.query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        allowed = []
        for m, rx, handler, auth in self._COMPILED:
            g = rx.match(path)
            if not g:
                continue
            if m != self.command:
                allowed.append(m)
                continue
            try:
                who = self._who() if auth else None
                return getattr(self, handler)(who, **g.groupdict())
            except LabError as e:
                if e.status == 429 and self.command in ('POST', 'PUT', 'PATCH'):
                    self._drain()                         # so the client reads "wait" and not a reset connection
                if e.status in (400, 411, 413) and self.command in ('POST', 'PUT', 'PATCH'):
                    self.close_connection = True          # the body may not have been read
                return self._error(e.status, e.message, **e.extra)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True              # the client went away, or sent nothing for timeout_s
                return None
            except Exception as e:                        # noqa: BLE001  never a traceback to the client
                if not self.server.quiet:
                    traceback.print_exc()
                return self._error(500, f'the server failed: {type(e).__name__}')
        if allowed:
            self.close_connection = True
            return self._error(405, f'{self.command} is not allowed here', allow=sorted(set(allowed)))
        self.close_connection = True
        return self._error(404, 'no such endpoint')

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _dispatch

    def _admin(self, who: Principal):
        if not who.admin:
            raise LabError(403, 'only a lab admin can do this')

    # ---------------------------------------------------------------- endpoints
    def health(self, who):
        self._json(200, {'service': SERVICE, 'api': API_VERSION, 'version': _version()})

    def whoami(self, who):
        self._json(200, who.to_dict())

    def list_projects(self, who):
        self._json(200, {'projects': self.server.store.projects(who)})

    def register(self, who):
        b = self._body_json(MAX_SMALL_JSON)
        doc = self.server.store.register(who, str(b.get('name') or ''), b.get('readers') or (),
                                         bool(b.get('share_fleet')), bool(b.get('share_records')))
        self._json(201, doc)

    def get_project(self, who, pid):
        self._json(200, self.server.store.project(who, pid))

    def patch_project(self, who, pid):
        b = self._body_json(MAX_SMALL_JSON)
        kw = {k: b[k] for k in ('readers', 'share_fleet', 'share_records', 'name') if k in b}
        self._json(200, self.server.store.patch(who, pid, **kw))

    def list_versions(self, who, pid):
        self._json(200, {'project': pid, 'versions': self.server.store.versions(who, pid)})

    def publish(self, who, pid):
        b = self._body_json()
        parent = b.get('parent', None)
        if parent is not None and (isinstance(parent, bool) or not isinstance(parent, int) or parent < 0):
            raise LabError(400, 'parent is a version number (0: none yet) or null')
        doc = self.server.store.publish(who, pid, b.get('manifest') or {}, str(b.get('message') or ''), parent,
                                        b.get('content_sha256') if isinstance(b.get('content_sha256'), str) else None)
        self._json(200 if doc.get('existing') else 201, doc)

    def get_version(self, who, pid, ref):
        self._json(200, self.server.store.version(who, pid, ref))

    def compare(self, who, pid):
        from ..core import project_dir as PD
        st = self.server.store
        a = st.version(who, pid, self.query.get('a') or 'head')
        b = st.version(who, pid, self.query.get('b') or 'head')
        pa, pb = self.server.cache.get(st, a), self.server.cache.get(st, b)
        doc = PD.diff(pa, pb, f'{pid}@{a["number"]}', f'{pid}@{b["number"]}')
        self._json(200, {'diff': doc, 'text': PD.diff_text(doc)})

    def missing(self, who):
        b = self._body_json(MAX_SMALL_JSON)
        shas = b.get('sha256') or []
        if not isinstance(shas, list) or len(shas) > 20000:
            raise LabError(400, 'sha256 is a list (at most 20000)')
        self._json(200, {'missing': self.server.store.missing(shas, who)})    # by who: never an existence oracle

    def put_blob(self, who, sha):
        n = self._length()
        doc = self.server.store.put_blob(who, sha, self.rfile, n, self.server.max_blob)
        self._json(201, doc)

    def get_blob(self, who, sha):
        st = self.server.store
        if not st.has_blob(sha) or not st.blob_readable(who, sha):
            raise LabError(404, 'no such file in a project you can read')
        fh, size = st.open_blob(sha)
        with fh:                                          # in pieces: a 1 GB mesh never sits in memory
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(size))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Content-SHA256', sha)
            self.end_headers()
            left = size
            while left > 0:
                chunk = fh.read(min(CHUNK, left))
                if not chunk:                             # the file shrank under us: the client sees a short body
                    self.close_connection = True
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def fleet_pool(self, who):
        from ..core import fleet_twin as FT
        st = self.server.store
        want = {x.strip() for x in (self.query.get('projects') or '').split(',') if x.strip()}
        sources, skipped = [], []
        for pdoc in st.projects(who):
            if want and pdoc['id'] not in want:
                continue
            if pdoc['team'] != who.team and not pdoc['share_fleet'] and not who.admin:
                skipped.append({'project': pdoc['id'], 'why': 'its team does not share its fleet'})
                continue
            if not pdoc['head']:
                continue
            v = st.version(who, pdoc['id'], 'head')
            p = self.server.cache.get(st, v)
            src = FT.pool_source(p, f'{pdoc["id"]}@{v["number"]}')
            if not src['vehicles'] and not src['observations']:
                continue
            src.update({'project': pdoc['id'], 'version': v['number'], 'digest': v['digest']})
            sources.append(src)
        for w in sorted(want - {s['project'] for s in sources} - {s['project'] for s in skipped}):
            skipped.append({'project': w, 'why': 'not readable, no version, or no fleet'})
        self._json(200, {'schema': FT.POOL_SCHEMA, 'sources': sources, 'skipped': skipped})

    def post_records(self, who):
        b = self._body_json()
        docs = b.get('records')
        if not isinstance(docs, list) or len(docs) > 10000:
            raise LabError(400, 'records is a list (at most 10000 per request)')
        self._json(200, self.server.store.add_records(who, str(b.get('project') or ''), docs, validate_record))

    def get_records(self, who):
        try:
            after, limit = int(self.query.get('after', 0)), int(self.query.get('limit', 500))
        except ValueError:
            raise LabError(400, 'after and limit are numbers') from None
        self._json(200, self.server.store.records(who, after, limit))

    def list_teams(self, who):
        self._admin(who)
        self._json(200, {'teams': self.server.store.teams()})

    def add_team(self, who):
        self._admin(who)
        self._json(201, {'team': self.server.store.add_team(str(self._body_json(MAX_SMALL_JSON).get('name') or ''),
                                                            who)})

    def list_tokens(self, who):
        self._admin(who)
        self._json(200, {'tokens': self.server.store.tokens()})

    def add_token(self, who):
        self._admin(who)
        b = self._body_json(MAX_SMALL_JSON)
        self._json(201, self.server.store.add_token(str(b.get('team') or ''), str(b.get('role') or 'member'),
                                                    str(b.get('name') or ''), who, days=b.get('days')))

    def revoke_token(self, who, tid):
        self._admin(who)
        if not self.server.store.revoke(int(tid), who):
            raise LabError(404, f'no token {tid}')
        self._json(200, {'revoked': int(tid)})

    def stats(self, who):
        self._admin(who)
        self._json(200, self.server.store.stats())


# =========================================================================== running it
def make_server(root: str, host: str = '127.0.0.1', port: int = DEFAULT_PORT, max_blob: int = MAX_BLOB,
                quiet: bool = False, create: bool = True, timeout_s: float = SOCKET_TIMEOUT,
                rate_limit: float = RATE_LIMIT, max_json: int = MAX_JSON, cert: str | None = None,
                key: str | None = None) -> LabServer:
    """The server on (host, port) over the lab folder root (port 0: a free port the system picks). cert and key (PEM
    files): it speaks HTTPS. timeout_s: seconds an idle connection is kept; rate_limit: requests a minute per token
    (0: no limit); max_json: the largest JSON body, bytes."""
    return LabServer((host, int(port)), LabStore(root, create=create), max_blob=max_blob, quiet=quiet,
                     timeout_s=timeout_s, rate_limit=rate_limit, max_json=max_json, cert=cert, key=key)


def serve_in_thread(server: LabServer) -> threading.Thread:
    th = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.1}, daemon=True)
    th.start()
    return th


def main(argv=None) -> int:
    """python -m vantage.lab {serve,init,token,revoke,teams,tokens,backup,gc,stats} … ; `vantage --lab-server ROOT`
    is `serve --root ROOT`."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--lab-server' in argv:
        i = argv.index('--lab-server')
        rest = argv[i + 1:]
        root = rest.pop(0) if rest and not rest[0].startswith('-') else None
        argv = ['serve'] + (['--root', root] if root else []) + rest
    ap = argparse.ArgumentParser(prog='vantage-lab', description='The Vantage lab server')
    sub = ap.add_subparsers(dest='cmd', required=True)

    def with_root(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument('--root', required=True, help='the lab folder (made if missing)')
        return p
    s = with_root('serve', 'run the server')
    s.add_argument('--host', default='127.0.0.1')
    s.add_argument('--port', type=int, default=DEFAULT_PORT)
    s.add_argument('--max-blob-mb', type=float, default=MAX_BLOB / 2 ** 20)
    s.add_argument('--max-json-mb', type=float, default=MAX_JSON / 2 ** 20, help='the largest JSON request (64)')
    s.add_argument('--timeout', type=float, default=SOCKET_TIMEOUT,
                   help='seconds a connection may send or take nothing before it is closed (60)')
    s.add_argument('--rate-limit', type=float, default=RATE_LIMIT,
                   help='requests a minute per token, then 429 (1200; 0: no limit)')
    s.add_argument('--cert', help='a PEM certificate (with its chain): the server speaks HTTPS itself')
    s.add_argument('--key', help='the certificate\'s private key (PEM), when it is not in --cert')
    s.add_argument('--quiet', action='store_true')
    i = with_root('init', 'make the lab and its first admin token')
    i.add_argument('--team', required=True)
    t = with_root('token', 'a new token (printed once)')
    t.add_argument('--team', required=True)
    t.add_argument('--role', default='member', choices=ROLES)
    t.add_argument('--name', default='')
    t.add_argument('--days', type=float, default=None, help='the token stops working after this many days')
    r = with_root('revoke', 'revoke a token by its id')
    r.add_argument('id', type=int)
    with_root('teams', 'list the teams')
    with_root('tokens', 'list the tokens (never the tokens themselves)')
    with_root('stats', 'counts and bytes')
    with_root('gc', 'remove uploads no version refers to (older than a day)')
    b = with_root('backup', 'a consistent copy of the lab folder')
    b.add_argument('dest')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'serve':
            if a.key and not a.cert:
                print('vantage lab: --key needs --cert', file=sys.stderr)
                return 2
            try:
                srv = make_server(a.root, a.host, a.port, int(a.max_blob_mb * 2 ** 20), a.quiet,
                                  timeout_s=a.timeout, rate_limit=a.rate_limit,
                                  max_json=int(a.max_json_mb * 2 ** 20), cert=a.cert, key=a.key)
            except ssl.SSLError as e:
                print(f'vantage lab: the certificate or key could not be read: {e}', file=sys.stderr)
                return 2
            if a.host not in ('127.0.0.1', 'localhost', '::1') and not a.cert:
                print('warning: the lab speaks plain HTTP: give it --cert and --key, or put a reverse proxy with '
                      'HTTPS in front of it (see vantage/lab/server.py)', file=sys.stderr)
            print(f'Vantage lab on {srv.url} (folder {os.path.abspath(a.root)}); Ctrl+C stops it', file=sys.stderr)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0
        st = LabStore(a.root, create=a.cmd == 'init')
        if a.cmd == 'init':
            tok = st.add_token(a.team, 'admin', 'first admin')
            print(json.dumps({'team': tok['team'], 'role': 'admin', 'token': tok['token'],
                              'note': 'shown once: keep it in a password manager'}, indent=1))
        elif a.cmd == 'token':
            print(json.dumps(st.add_token(a.team, a.role, a.name, days=a.days), indent=1))
        elif a.cmd == 'revoke':
            return 0 if st.revoke(a.id) else 1
        elif a.cmd == 'teams':
            print('\n'.join(st.teams()))
        elif a.cmd == 'tokens':
            print(json.dumps(st.tokens(), indent=1))
        elif a.cmd == 'stats':
            print(json.dumps(st.stats(), indent=1))
        elif a.cmd == 'gc':
            print(json.dumps(st.gc(), indent=1))
        elif a.cmd == 'backup':
            print(json.dumps(st.backup(a.dest), indent=1))
        return 0
    except LabError as e:
        print(f'vantage lab: {e.message}', file=sys.stderr)
        return 2
    except OSError as e:
        print(f'vantage lab: {e}', file=sys.stderr)
        return 2
