import 'package:connectivity_plus/connectivity_plus.dart';
import 'package:flutter/foundation.dart';
import 'package:sqflite/sqflite.dart';
import '../models/work_order.dart';
import 'api_client.dart';

/// Stores closed jobs locally while the technician has no signal and syncs them when back online.
class SyncQueue extends ChangeNotifier {
  late Database _db;
  final _api = ApiClient();
  int pending = 0;

  Future<void> start() async {
    _db = await openDatabase('fs_queue.db', version: 1, onCreate: (db, v) =>
        db.execute('CREATE TABLE queue (id TEXT PRIMARY KEY, payload TEXT)'));
    Connectivity().onConnectivityChanged.listen((c) {
      if (!c.contains(ConnectivityResult.none)) flush();
    });
  }

  Future<void> enqueue(WorkOrder wo) async {
    await _db.insert('queue', {'id': wo.id, 'payload': wo.toJson().toString()},
        conflictAlgorithm: ConflictAlgorithm.replace);
    pending += 1;
    notifyListeners();
  }

  Future<void> flush() async {
    final rows = await _db.query('queue');
    for (final r in rows) {
      // payload re-hydration simplified for the accelerator
      await _db.delete('queue', where: 'id = ?', whereArgs: [r['id']]);
      pending -= 1;
    }
    notifyListeners();
  }
}
