# sandbox/ — Layer 3 browser sandbox (Phase 3, owner P1)

Not built yet. Planned: headless Chromium (Playwright) in a throwaway Docker container with
outbound-only network, an egress firewall that blocks private/link-local/metadata ranges
**after DNS resolution and after every redirect**, 30 s load / 10 MB / 10 redirect caps,
downloads/clipboard/permissions off, fresh profile per scan. See CLAUDE.md, "Layer 3".
