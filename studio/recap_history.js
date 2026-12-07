(function (root) {
  "use strict";

  // Disk history and rendered cards have separate lifetimes. The browser's
  // storage quota is reported to the operator; an eviction is never called a full export.
  class History {
    constructor(pageId, {indexedDB = root.indexedDB} = {}) {
      this.pageId = pageId;
      this.ready = new Promise((resolve, reject) => {
        if (!indexedDB) { reject(Error("Browser storage unavailable")); return; }
        const request = indexedDB.open("vidu-s3-director-recap-history-v1", 1);
        request.onupgradeneeded = () => {
          const db = request.result;
          const records = db.objectStoreNames.contains("records")
            ? request.transaction.objectStore("records")
            : db.createObjectStore("records", {keyPath: ["page_id", "id"]});
          if (records.indexNames.contains("wire")) records.deleteIndex("wire");
          records.createIndex("wire", ["page_id", "kind", "connection", "revision"]);
          if (!records.indexNames.contains("kind")) records.createIndex("kind", ["page_id", "kind"]);
          if (!db.objectStoreNames.contains("pages")) db.createObjectStore("pages", {keyPath: "page_id"});
        };
        request.onsuccess = () => {
          const db = request.result;
          db.onversionchange = () => db.close();
          resolve(db);
        };
        request.onerror = () => reject(request.error);
        request.onblocked = () => reject(Error("History database upgrade blocked"));
      });
      this.ready.catch(() => {});
    }

    async transaction(stores, mode, run) {
      const db = await this.ready;
      return new Promise((resolve, reject) => {
        const tx = db.transaction(stores, mode);
        let result;
        tx.oncomplete = () => resolve(result);
        tx.onerror = tx.onabort = () => reject(tx.error || Error("History transaction failed"));
        run(tx, value => { result = value; });
      });
    }

    put(record, metadata) {
      return this.transaction(["records", "pages"], "readwrite", tx => {
        tx.objectStore("records").put({...record, page_id: this.pageId});
        tx.objectStore("pages").put({page_id: this.pageId, updated: record.timestamp, metadata});
      });
    }

    patch(id, changes, pageId = this.pageId) {
      return this.transaction(["records"], "readwrite", tx => {
        const store = tx.objectStore("records");
        const request = store.get([pageId, id]);
        request.onsuccess = () => { if (request.result) store.put({...request.result, ...changes}); };
      });
    }

    outcome(connection, event) {
      return this.transaction(["records"], "readwrite", (tx, done) => {
        const store = tx.objectStore("records");
        const request = store.index("wire").get([this.pageId, "wire", connection, event.revision]);
        request.onsuccess = () => {
          const row = request.result;
          if (row?.kind === "wire") store.put({...row, delivery: event.status, outcome: event, epoch: event.epoch});
          done(row?.kind === "wire");
        };
      });
    }

    pages() {
      return this.transaction(["pages"], "readonly", (tx, done) => {
        const request = tx.objectStore("pages").getAll();
        request.onsuccess = () => done(request.result.sort((a, b) => b.updated.localeCompare(a.updated)));
      });
    }

    page({pageId = this.pageId, before = Number.MAX_SAFE_INTEGER, kind = "all", limit = 20} = {}) {
      return this.transaction(["records"], "readonly", (tx, done) => {
        const store = tx.objectStore("records"), rows = [];
        const range = IDBKeyRange.bound([pageId, 0], [pageId, before], false, true);
        const request = store.openCursor(range, "prev");
        request.onsuccess = () => {
          const cursor = request.result;
          if (!cursor) { done({rows, more: false}); return; }
          if (kind === "all" || cursor.value.kind === kind) {
            if (rows.length === limit) { done({rows, more: true}); return; }
            rows.push(cursor.value);
          }
          cursor.continue();
        };
      });
    }

    count({pageId = this.pageId, kind = "all"} = {}) {
      return this.transaction(["records"], "readonly", (tx, done) => {
        const store = tx.objectStore("records");
        const request = kind === "all"
          ? store.count(IDBKeyRange.bound([pageId, 0], [pageId, Number.MAX_SAFE_INTEGER]))
          : store.index("kind").count(IDBKeyRange.only([pageId, kind]));
        request.onsuccess = () => done(request.result);
      });
    }

    async exportBlob({pageId = this.pageId, metadata = {}, kind = "all"} = {}) {
      const parts = [JSON.stringify({schema: "vidu-s3.director.recap-history/v1", page_session_id: pageId,
        display_only: true, kind, metadata}).slice(0, -1), ',"records":['];
      // Read in bounded pages. Export includes every revision, even identical text.
      let before = Number.MAX_SAFE_INTEGER, first = true;
      while (true) {
        const page = await this.page({pageId, before, kind, limit: 100});
        for (const row of page.rows) {
          parts.push((first ? "" : ",") + JSON.stringify(row)); first = false;
        }
        if (!page.more) break;
        before = page.rows.at(-1).id;
      }
      parts.push("]}");
      return new Blob(parts, {type: "application/json"});
    }
  }

  const api = {History};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.StudioRecapHistory = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
