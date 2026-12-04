#!/usr/bin/env bash
set -euo pipefail
mkdir -p public/images
curl --fail --location --retry 3 \
  'https://www3.nasa.gov/specials/ocean-worlds/images/blue-marble.png' \
  --output public/images/earth.png
printf 'NASA Earth image saved at public/images/earth.png\n'
