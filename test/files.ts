// Node can't fetch files, which is how the worker gets OpenCV on a page.
import { readFile } from 'node:fs/promises'

export let downloads = 0

export async function fetchFile(url: URL): Promise<Response> {
  downloads++
  return new Response(await readFile(url), { headers: { 'content-type': 'application/wasm' } })
}
Object.assign(globalThis, { fetch: fetchFile })
