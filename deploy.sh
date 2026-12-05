#!/bin/bash
# Usage: GCP_USER=<ssh-user> ./deploy.sh <GCP_IP>
# Example: GCP_USER=deployer ./deploy.sh 34.xx.xx.xx
#
# Optional overrides: IMAGE_NAME (default hermes-core), REMOTE_DIR (default
# hermes_core, relative to the remote user's home; no "~", a local shell would
# expand it), SSH_KEY. The data volume is named by DATA_VOLUME in .env
# (see docker-compose.gcp.yml); an existing deployment keeps its data only if
# DATA_VOLUME names its current volume exactly.

set -e

GCP_IP="${1:?Usage: ./deploy.sh <GCP_IP>}"
GCP_USER="${GCP_USER:?Set GCP_USER to the SSH user on the VM}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/google_compute_engine}"
IMAGE_NAME="${IMAGE_NAME:-hermes-core}"
REMOTE_DIR="${REMOTE_DIR:-hermes_core}"

if [[ ! "$IMAGE_NAME" =~ ^[A-Za-z0-9._/:-]+$ ]]; then
    echo "IMAGE_NAME '$IMAGE_NAME' must be a plain docker image reference" >&2; exit 1
fi
if [[ ! "$REMOTE_DIR" =~ ^[A-Za-z0-9._-][A-Za-z0-9._/-]*$ ]]; then
    echo "REMOTE_DIR '$REMOTE_DIR' must be a path relative to the remote home (no ~, no leading /)" >&2; exit 1
fi
# A tag (':') or namespace ('/') is not valid in a file name.
TAR_FILE="$(printf '%s' "$IMAGE_NAME" | tr ':/' '__').tar.gz"

echo "==> Building image..."
docker build -t "$IMAGE_NAME" .

echo "==> Saving image to $TAR_FILE..."
docker save "$IMAGE_NAME" | gzip > "$TAR_FILE"

echo "==> Creating remote directory..."
ssh -i "$SSH_KEY" "$GCP_USER@$GCP_IP" "mkdir -p $REMOTE_DIR"

echo "==> Uploading image (this may take a while)..."
scp -i "$SSH_KEY" "$TAR_FILE" "$GCP_USER@$GCP_IP:$REMOTE_DIR/"

echo "==> Uploading compose file and configs..."
scp -i "$SSH_KEY" docker-compose.gcp.yml "$GCP_USER@$GCP_IP:$REMOTE_DIR/docker-compose.yml"
scp -i "$SSH_KEY" .env "$GCP_USER@$GCP_IP:$REMOTE_DIR/.env"
# Record the image in the remote .env, so a later plain `docker compose up` on
# the VM uses the same image (compose reads .env for ${IMAGE_NAME}).
ssh -i "$SSH_KEY" "$GCP_USER@$GCP_IP" "echo >> $REMOTE_DIR/.env && echo 'IMAGE_NAME=$IMAGE_NAME' >> $REMOTE_DIR/.env"

echo "==> Loading image on GCP..."
# Remove the tarball once loaded.
ssh -i "$SSH_KEY" "$GCP_USER@$GCP_IP" "docker load < $REMOTE_DIR/$TAR_FILE && rm -f $REMOTE_DIR/$TAR_FILE"

echo "==> Starting containers..."
ssh -i "$SSH_KEY" "$GCP_USER@$GCP_IP" "cd $REMOTE_DIR && docker compose up -d"

echo "==> Cleaning up local tar..."
rm "$TAR_FILE"

echo "==> Done! Backend running on $GCP_IP:8000"
