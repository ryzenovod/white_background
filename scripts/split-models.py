import hashlib,json,pathlib
root=pathlib.Path("public/vision")
for kind in ("person","walls"):
    source=root/(kind+".onnx")
    size=source.stat().st_size
    pieces=[]
    digest=hashlib.sha256()
    with source.open("rb") as f:
        while chunk:=f.read(8*1024*1024):
            digest.update(chunk)
            name=kind+"-"+hashlib.sha256(chunk).hexdigest()[:20]+".bin"
            (root/name).write_bytes(chunk)
            pieces.append({"name":name,"bytes":len(chunk)})
    (root/(kind+".json")).write_text(json.dumps({"bytes":size,"sha256":digest.hexdigest(),"parts":pieces},separators=(",",":")))
    source.unlink()
    print("MODEL_ASSETS",kind,size,len(pieces),digest.hexdigest())
