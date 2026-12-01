# Security

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting: open the repository's **Security** tab, choose **Advisories**, then **Report a
vulnerability** (<https://github.com/Sherin-SEF-AI/Vantage/security/advisories/new>). Only the maintainers see the
report.

Please include:

- the Vantage version (`vantage --version`) and how it was installed (bundle or from source), and the operating system;
- what an attacker needs (a crafted project file, a recording, network access to a port …) and what they gain;
- the steps or a small file that shows the problem.

You should get a first answer within a week. Once a fix is ready it is released and the advisory is published with
credit to the reporter, unless you ask not to be named.

## Supported versions

Fixes go into the newest release. Older releases are not patched: update to the newest one.

## What counts

Vantage is a desktop application that reads files you give it and, when you turn them on, talks to services you
configure. Reports in these areas are especially welcome:

- opening a project (`.vantage` file or project folder), a mesh (OBJ, STL, GLB, STEP), a drive log or a ROS 2 bag
  that runs code, writes outside the folder it was told to use, or exhausts memory with a small file;
- the assistant, the MCP server, the lab server or the edge daemon doing something the user did not approve, or
  accepting requests from where they should not;
- an API key or token being written to a project file, an export, a log or a bug report;
- the bundles or the installer scripts installing or running something they should not.

A crash on a malformed file without any of the above is a bug: please open a normal issue.
