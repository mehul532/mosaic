#!/bin/sh
set -eu

if [ "${MOSAIC_STORAGE_BACKEND:-memory}" = "postgres" ]; then
    mosaic db-setup
fi

exec "$@"
