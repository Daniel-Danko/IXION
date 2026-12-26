#!/bin/bash
# Fetches the LAST field dump (plasma density, potential) of every run, plus the mid-run dump,
# for the side-view figures. Result: ~/ixion_fields.zip (a few tens of MB)
P=$(gcloud config get-value project 2>/dev/null); B=gs://${P}-ixion/run
D=~/ixion_fields; rm -rf $D ~/ixion_fields.zip; mkdir -p $D
for O in $(gsutil ls -d "$B/rzpic_*_output/" 2>/dev/null); do
  N=$(basename $O); mkdir -p $D/$N
  F=$(gsutil ls "${O}fields/openpmd_*.h5" 2>/dev/null | sort -V)
  n=$(echo "$F" | grep -c h5)
  LAST=$(echo "$F" | tail -1); MID=$(echo "$F" | sed -n "$(( (n+1)/2 ))p")
  for f in $MID $LAST; do gsutil -q cp "$f" $D/$N/; done
  echo "$N: $n dumps in bucket, fetched: $(ls $D/$N | tr '\n' ' ')"
done
cd ~ && zip -qr ixion_fields.zip ixion_fields && ls -lh ~/ixion_fields.zip
echo "Download it with the Cloud Shell menu (three dots) > Download > ixion_fields.zip"
