"""Windows DPAPI + protected-ACL storage for restricted supervisor telemetry."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import os
from pathlib import Path
import subprocess


class DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _blob(data: bytes) -> tuple[DATA_BLOB, object]:
    backing = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    return DATA_BLOB(len(data), backing), backing


def dpapi_protect(data: bytes) -> bytes:
    if os.name != "nt":
        raise RuntimeError("Restricted E5 audit storage requires Windows DPAPI")
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    protect = crypt.CryptProtectData
    protect.argtypes = [ctypes.POINTER(DATA_BLOB), wintypes.LPCWSTR,
                        ctypes.POINTER(DATA_BLOB), wintypes.LPVOID, wintypes.LPVOID,
                        wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
    protect.restype = wintypes.BOOL
    source, keepalive = _blob(data)
    output = DATA_BLOB()
    if not protect(ctypes.byref(source), "QFL_IDS supervisor mechanism audit", None,
                   None, None, 1, ctypes.byref(output)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        kernel.LocalFree(output.pbData)


def dpapi_unprotect(ciphertext: bytes) -> bytes:
    if os.name != "nt":
        raise RuntimeError("Restricted E5 audit storage requires Windows DPAPI")
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    unprotect = crypt.CryptUnprotectData
    unprotect.argtypes = [ctypes.POINTER(DATA_BLOB), ctypes.POINTER(wintypes.LPWSTR),
                          ctypes.POINTER(DATA_BLOB), wintypes.LPVOID, wintypes.LPVOID,
                          wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
    unprotect.restype = wintypes.BOOL
    source, keepalive = _blob(ciphertext)
    output, description = DATA_BLOB(), wintypes.LPWSTR()
    if not unprotect(ctypes.byref(source), ctypes.byref(description), None,
                     None, None, 1, ctypes.byref(output)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        kernel.LocalFree(output.pbData)
        if description:
            kernel.LocalFree(description)


def _current_user_sid() -> str:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value"],
        check=True, capture_output=True, text=True,
    )
    sid = result.stdout.strip()
    if not sid.startswith("S-1-"):
        raise RuntimeError("Could not resolve current Windows user SID")
    return sid


def _acl_state(path: Path) -> tuple[bool, set[str]]:
    class ACL_SIZE_INFORMATION(ctypes.Structure):
        _fields_ = [("AceCount", wintypes.DWORD), ("AclBytesInUse", wintypes.DWORD),
                    ("AclBytesFree", wintypes.DWORD)]
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    dacl = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    get_info = advapi.GetNamedSecurityInfoW
    get_info.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                         ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    get_info.restype = wintypes.DWORD
    # SE_FILE_OBJECT=1, DACL_SECURITY_INFORMATION=0x4.
    status = get_info(str(path), 1, 0x4, None, None, ctypes.byref(dacl), None,
                      ctypes.byref(descriptor))
    if status:
        raise OSError(status, "GetNamedSecurityInfoW failed")
    try:
        info = ACL_SIZE_INFORMATION()
        if not advapi.GetAclInformation(dacl, ctypes.byref(info), ctypes.sizeof(info), 2):
            raise ctypes.WinError(ctypes.get_last_error())
        entries: set[str] = set()
        for index in range(info.AceCount):
            ace = ctypes.c_void_p()
            if not advapi.GetAce(dacl, index, ctypes.byref(ace)):
                raise ctypes.WinError(ctypes.get_last_error())
            header = ctypes.string_at(ace, 4)
            ace_type, ace_flags = header[0], header[1]
            if ace_type != 0:  # ACCESS_ALLOWED_ACE_TYPE only; deny/other ACEs fail closed.
                entries.add(f"OTHER|{ace_type}|{ace_flags}")
                continue
            mask = ctypes.cast(ctypes.c_void_p(ace.value + 4), ctypes.POINTER(wintypes.DWORD)).contents.value
            sid_ptr = ctypes.c_void_p(ace.value + 8)
            sid_text = wintypes.LPWSTR()
            if not advapi.ConvertSidToStringSidW(sid_ptr, ctypes.byref(sid_text)):
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                entries.add(f"{sid_text.value}|{ace_flags}|{mask}")
            finally:
                kernel.LocalFree(ctypes.cast(sid_text, ctypes.c_void_p))
        # DACL protection means no ACE has the inherited flag. It is also
        # independently checked per entry below.
        protected = not any((int(item.rsplit("|", 2)[1]) & 0x10)
                            for item in entries if item.count("|") == 2)
        return protected, entries
    finally:
        if descriptor:
            kernel.LocalFree(descriptor)


def prepare_private_directory(path: Path, *, create: bool) -> None:
    """Create/verify a directory with explicit current-user and SYSTEM access only."""
    if os.name != "nt":
        raise RuntimeError("Restricted E5 audit storage is only supported on Windows")
    path = Path(path).resolve(strict=False)
    if create:
        path.mkdir(parents=False, exist_ok=False)
        sid = _current_user_sid()
        subprocess.run(["icacls.exe", str(path), "/inheritance:r", "/grant:r",
                        f"*{sid}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"],
                       check=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    elif not path.is_dir():
        raise RuntimeError("Private audit directory does not exist for ACL verification")
    sid = _current_user_sid()
    protected, entries = _acl_state(path)
    expected = {sid, "S-1-5-18"}
    seen: set[str] = set()
    for item in entries:
        fields = item.split("|")
        if len(fields) != 3 or (int(fields[1]) & 0x10) or int(fields[2]) != 0x1F01FF:
            raise RuntimeError("Audit directory ACL contains a non-private or insufficient ACE")
        seen.add(fields[0])
    if not protected or seen != expected:
        raise RuntimeError("Audit directory ACL is not restricted to the current user and SYSTEM")
    sentinel = b"QFL_IDS private audit storage self-check"
    if dpapi_unprotect(dpapi_protect(sentinel)) != sentinel:
        raise RuntimeError("DPAPI in-memory self-check failed")


def write_encrypted_json(path: Path, payload: dict) -> str:
    """Persist only DPAPI ciphertext; plaintext exists only in caller memory."""
    path = Path(path)
    if path.exists() or not path.parent.is_dir():
        raise RuntimeError("Restricted telemetry destination exists or parent is unavailable")
    plaintext = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode("utf-8")
    ciphertext = b"QFLDPAPI1\0" + dpapi_protect(plaintext)
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        raise RuntimeError("Restricted telemetry temporary file already exists")
    with temp.open("xb") as stream:
        stream.write(ciphertext)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    # Re-read/decrypt in memory and verify, without writing plaintext to disk.
    stored = path.read_bytes()
    if not stored.startswith(b"QFLDPAPI1\0") or dpapi_unprotect(stored[10:]) != plaintext:
        raise RuntimeError("Restricted telemetry ciphertext verification failed")
    protected, entries = _acl_state(path)
    sid = _current_user_sid()
    if protected or {item.split("|")[0] for item in entries} != {sid, "S-1-5-18"}:
        raise RuntimeError("Telemetry file ACL does not inherit only the restricted directory access")
    for item in entries:
        fields = item.split("|")
        if len(fields) != 3 or not (int(fields[1]) & 0x10) or int(fields[2]) != 0x1F01FF:
            raise RuntimeError("Telemetry file ACL contains an unexpected ACE")
    return hashlib.sha256(stored).hexdigest()

