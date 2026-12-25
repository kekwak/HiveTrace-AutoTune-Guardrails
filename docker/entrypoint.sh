#!/bin/sh
set -eu

case "${1:-}" in
    gt|guardrail-tuner) command=$1; shift; exec "/usr/local/bin/$command" "$@" ;;
    /usr/local/bin/gt-container) shift; exec /usr/local/bin/gt-container "$@" ;;
    ssh) ;;
    *) exec /usr/local/bin/gt "$@" ;;
esac

if [ "$#" != 1 ] || [ -z "${PUBLIC_KEY:-}" ]; then
    echo 'SSH requires the single argument ssh and Runpod PUBLIC_KEY' >&2
    exit 1
fi

umask 077
install -d -m 0755 /run/sshd
install -d -m 0700 /root/.ssh
keys=/root/.ssh/authorized_keys
# Accept plain OpenSSH keys, never authorized_keys options or shell fragments.
printf '%s\n' "$PUBLIC_KEY" | awk '
    NF == 0 { next }
    $1 !~ /^(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(256|384|521))$/ || NF < 2 { exit 1 }
    { print $1, $2 }
' > "$keys"
unset PUBLIC_KEY
chmod 0600 "$keys"
test -s "$keys"
while read -r kind data; do
    printf '%s %s\n' "$kind" "$data" | ssh-keygen -lf - >/dev/null
done < "$keys"
ssh-keygen -A
exec /usr/sbin/sshd -D -e -f /dev/null \
    -o UsePAM=yes -o PermitRootLogin=prohibit-password \
    -o AuthenticationMethods=publickey -o PasswordAuthentication=no \
    -o KbdInteractiveAuthentication=no -o AllowUsers=root -o DisableForwarding=yes \
    -o "SetEnv=GT_BUILTIN_ENV=$GT_BUILTIN_ENV XDG_CACHE_HOME=$XDG_CACHE_HOME HF_HOME=$HF_HOME"
