"""Prespecified strong source-only, original-index line-location baselines."""
def cheap_orders(source):
 lines=source.splitlines(keepends=True);n=len(lines);eof=n+1
 returns=[i for i,line in enumerate(lines,1) if line.lstrip().startswith(("return ","return\n","return\t")) or line.strip()=="return"]
 code=[i for i,line in enumerate(lines,1) if line.strip()];blank=[i for i,line in enumerate(lines,1) if not line.strip()]
 def order(priority):
  result=list(dict.fromkeys(priority+list(range(1,n+2))))
  assert sorted(result)==list(range(1,n+2));return result
 return {"first_return_or_eof":order(returns+code+blank+[eof] if returns else [eof]+code+blank),"last_nonblank":order(list(reversed(code))+list(reversed(blank))+[eof]),"return_then_last":order(([returns[0]] if returns else [eof])+([code[-1]] if code else [])+returns+code+blank+[eof])}
