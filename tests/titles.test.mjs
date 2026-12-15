import test from "node:test";
import assert from "node:assert/strict";
import { autoTitle, matchesChat } from "../ui/titles.mjs";

test("greetings give way to the first topic", () => {
  const messages = [
    { role: "user", content: "hey there" },
    { role: "assistant", content: "Hi!" },
    { role: "user", content: "how are you today?" },
  ];
  assert.equal(autoTitle(messages), "New conversation");
  messages.push({
    role: "user",
    content: "anyways what is the code for reversing a linked list ?",
  });
  assert.equal(autoTitle(messages), "Reversing a linked list");
});
test("use typed prompt and support renamed-title searches", () => {
  const messages = [
    {
      role: "user",
      display: "Please explain recursive functions.",
      content: "Please explain recursive functions. Attached text: abc",
    },
  ];
  assert.equal(autoTitle(messages), "Recursive functions");
  assert.ok(matchesChat({ title: "My course notes", messages }, "COURSE"));
});
