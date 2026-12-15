// Titles never require a second model request. Prefer the first real question.
const opener =
  /^(?:(?:hey|hello|hi|hiya|yo|sup|howdy|good (?:morning|afternoon|evening))(?: there| larpy| bro)?|anyways?|please|thanks?(?: you)?|thank you|ok(?:ay)?|so|well|bro|alright|cool|nice|great|sure|how are you(?: doing)?(?: today)?|who are you|how r u|what can you do|are you there|can you help(?: me)?(?=[?!.]*$)|what['’]s up|how['’]s it going)(?:[\s.,!?:—-]+|$)/i;
const filler =
  /^(?:(?:can|could|would|will) you (?:please )?|(?:help me |i (?:need|want) (?:you to |help (?:with )?)?|(?:give|show|tell) me (?:the )?)|(?:what(?: is|['’]s) )?(?:the )?(?:code|syntax) (?:for|to) |how (?:do|can|should) (?:i|we) |how to |(?:explain|describe) (?:to me )?)/i;
export function topic(prompt) {
  let title =
    prompt
      .replace(/```[\s\S]*/g, "")
      .trim()
      .split(/\n/)
      .filter(Boolean)
      .map((line) => line.replace(/^[#>\s]+/, "").trim())
      .map((line) => {
        while (opener.test(line)) line = line.replace(opener, "");
        return line;
      })
      .find(Boolean) || "";
  title = title.replace(/[`*]/g, "").replace(/\s+/g, " ").trim();
  const original = title;
  while (filler.test(title)) title = title.replace(filler, "");
  title = (title || original).replace(/[.!?,;:\s]+$/g, "").trim();
  if (!title) return "";
  const words = title.split(" ");
  let short = words.slice(0, 8).join(" ");
  if (short.length > 50) short = short.slice(0, 50).replace(/\s+\S*$/, "");
  if (short !== title)
    short =
      short.replace(/\s+(?:a|the|an|to|for|in|and|of|that|with|on|or)$/i, "") +
      "…";
  return short[0].toUpperCase() + short.slice(1);
}
export function autoTitle(messages) {
  for (const m of messages) {
    if (m.role !== "user") continue;
    const title = topic(m.display || m.content);
    if (title) return title;
    if (m.filename) return m.filename;
  }
  return "New conversation";
}
export const matchesChat = (s, query) =>
  [s.title, ...s.messages.map((m) => m.content)].some((t) =>
    t.toLowerCase().includes(query.trim().toLowerCase()),
  );
