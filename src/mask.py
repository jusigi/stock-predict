"""실행 기록에서 거래소 아이디·비밀번호를 가린다 (기록 파일은 저장소에 남으므로)."""
import os
import sys

secrets = [s for s in (os.environ.get("KRX_ID"), os.environ.get("KRX_PW")) if s]
for line in sys.stdin:
    for s in secrets:
        line = line.replace(s, "***")
    sys.stdout.write(line)
    sys.stdout.flush()
