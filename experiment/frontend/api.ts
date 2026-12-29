export async function post<T>(path: string, fields: Record<string, unknown> = {}): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(fields),
  })
  const body = await response.json()
  if (!response.ok) throw Error(body.error)
  return body
}
