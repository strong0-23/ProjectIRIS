"""Sample-only download of evaluation data ("data packs"), used by ``eval/fetch_pack.py``.

Every module in this subpackage uses the Python standard library only, so the owner can run the
fetch on a fresh Windows, macOS or Linux machine before installing anything. A test checks this
by importing ``eval/fetch_pack.py`` with site-packages disabled.

- ``safepath``: archive member names to safe, portable relative paths (Windows rules included).
- ``remote``: HTTP downloads with retries, and ``RemoteFile``, a seekable file over HTTP range
  requests (exact ``206``/``Content-Range`` answers only) so one member of a remote archive can be
  read without fetching the rest.
- ``zipread``: the archive reader (ZIP64, archives over 4 GB without ZIP64, local header checks,
  Deflate64 via ``inflate64``, WinZip AES via ``aes``, ZipCrypto).
- ``diagnose``: ``fetch_pack.py --diagnose``, directory facts and layout without content.
- ``lock``: ``eval/locks/<dataset>.lock.json`` (sizes and sha256 of every file fetched).
- ``sources``: opening a manifest source (whole file, remote zip, per-file URL, figshare item).
- ``planners``: per-dataset rules that list a dataset's pages (IDs, categories, groups) from
  archive directories or index files, and name the files each page needs.
- ``fetch``: the run: licence gate, page list, split rule, frozen split check, fetch, lock,
  ``raw/<dataset>/pack.json`` and the summary.
"""
