// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

const SETTINGS = {
  version: "0.2.0",
  site: "https://nimil785477.github.io/diagram2code/", // where shared links open
  repository: "https://github.com/Nimil785477/diagram2code",
  // Where feedback and shared diagrams are sent. Empty: nothing is sent, and feedback opens a
  // form on GitHub. An address here must also be allowed by connect-src in every page.
  collector: "https://kdpsushfnqkatteltsvl.supabase.co/functions/v1/lesson",
  terms: "2026-12-28", // the version of privacy.html that people agree to
};

/** What this browser remembers for the app. Nothing here is sent anywhere. */
const memory = {
  read(key, otherwise) {
    try {
      return JSON.parse(localStorage.getItem(`diagram2code.${key}`)) ?? otherwise;
    } catch {
      return otherwise;
    }
  },
  write(key, value) {
    try {
      if (value === undefined) localStorage.removeItem(`diagram2code.${key}`);
      else localStorage.setItem(`diagram2code.${key}`, JSON.stringify(value));
      return true;
    } catch {
      return false; // full, or not allowed in this browser
    }
  },
};
